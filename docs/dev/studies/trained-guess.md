# How well can a trained guess name the experts a layer picks?

Worth building: build the untrained input first, and it is b; the correction comes after an engine A/B shows that the drive's spare time is the limit. On decode, a to b at d=1 raises recall from 36 to 53 % and precision from 12 to 27 % on 35B, and from 44 to 57 % and 21 to 39 % on Flash-Next; at d=2 from 27 to 43 % and 6 to 10 % on 35B, and from 36 to 47 % and 13 to 21 % on Flash-Next (b named/picked %: 52.6/27.2 and 42.6/9.8, 56.8/38.5 and 46.6/21.0). That is 80-89 % of the recall gain at d=1 and 2 with no file, no fit, no per-quant data and no language dependence. The correction then is a rank-64 file of 70 MB on Qwen4-35B-A3B Q6_K and 116 MB on Qwen3.8-Flash-Next IQ2_XS; rank 16 (17 and 29 MB) keeps 47-83 % of d's recall gain over c and 41-81 % of its precision gain, rank 64 (70 and 116 MB) keeps nearly all of it (84-109 % recall, 71-88 % precision). Training adds 2 to 8 points of recall in decode and 4 to 7 points of precision, and at equal recall the correction reads 28 to 40 % fewer wasted bytes than c at d=1 and 2 (decode, from the curve); at d=3 and 4 plain c cannot reach its recall at the three bars. The shared expert in c is worth about 1 to 2 points over b, and about 1 once trained (e against d), so b, without the shared expert, is the input to build first. On German the precision does not gain (the fit is English). At d=1..4 the share of named cold experts picked rises from 31/11/7/5 % to 36/17/12/9 % on 35B and from 42/23/15/10 % to 49/29/20/15 % on Flash-Next against plain c; at d=3 and 4 on decode only 9 to 20 % are picked, so most read-ahead bytes are for nothing. The dense f32 matrix of the router shape is 247 MB and 771 MB. What an engine gains is not claimed.

## Qwen4-35B-A3B Q6_K

Generated rows (decode) lead: K = 8 named, all judging texts pooled (share of missing picks named / share of named cold experts picked, %):

| d | a | c | d | f64 | untrained recall | untrained precision |
|---|---|---|---|---|---|---|
| 1 | 35.9/12.1 | 54.7/30.7 | 57.0/35.7 | 57.2/34.9 | 89 % | 79 % |
| 2 | 27.1/5.6 | 44.0/11.4 | 48.1/17.1 | 47.8/16.5 | 80 % | 50 % |
| 3 | 24.7/4.8 | 35.8/6.9 | 41.7/11.5 | 41.4/10.6 | 65 % | 31 % |
| 4 | 25.8/4.3 | 30.1/5.0 | 37.9/8.9 | 37.2/7.8 | 36 % | 15 % |

By kind, retained d, K = 8 named (G named/picked %, then P named/picked %):

| d | chat | code | german | maths | prose | tool |
|---|---|---|---|---|---|---|
| 1 | G 65.4/49.8; P 70.6/63.0 | G 54.0/35.6; P 71.6/66.6 | G 51.8/22.4; P 74.0/65.7 | G 55.3/31.5; P 69.1/59.2 | G 47.2/26.2; P 73.4/67.5 | G 66.4/55.7; P 72.6/67.3 |
| 2 | G 58.7/29.8; P 61.4/48.3 | G 45.0/20.5; P 63.1/54.1 | G 42.3/7.9; P 66.3/45.0 | G 44.7/13.9; P 61.9/43.4 | G 37.7/9.4; P 64.7/48.9 | G 57.9/35.5; P 64.8/53.7 |
| 3 | G 53.8/22.0; P 56.3/41.4 | G 38.3/15.4; P 57.7/49.6 | G 34.5/4.1; P 61.9/37.0 | G 37.2/9.9; P 57.1/36.7 | G 31.0/6.1; P 59.0/41.4 | G 52.1/25.5; P 59.8/46.8 |
| 4 | G 49.3/17.0; P 52.1/35.6 | G 34.6/12.4; P 52.6/43.7 | G 31.6/2.9; P 58.1/30.1 | G 35.6/8.3; P 52.9/31.9 | G 24.5/3.9; P 54.8/36.8 | G 49.1/21.7; P 56.1/41.9 |

Prompt rows second (a prompt reads an expert once for many rows): K = 8 named, all judging texts pooled (share of missing picks named / share of named cold experts picked, %):

| d | a | c | d | f64 | untrained recall | untrained precision |
|---|---|---|---|---|---|---|
| 1 | 50.5/36.1 | 67.4/58.5 | 71.8/64.8 | 70.7/63.0 | 79 % | 78 % |
| 2 | 42.1/25.9 | 56.2/39.2 | 63.6/48.9 | 61.3/46.4 | 65 % | 58 % |
| 3 | 39.3/22.4 | 48.4/29.0 | 58.6/42.0 | 55.3/38.7 | 47 % | 34 % |
| 4 | 37.3/19.6 | 41.8/22.9 | 54.3/36.3 | 50.5/32.2 | 27 % | 20 % |

Margin curve of retained d: bar from out-of-fold fitting logits, prompt and generated apart; cell is G named % / picked % / wasted MB per token; P likewise (target precision 50, 35, 20 %). The bars are out of fold, but the two fitting texts of a kind are folds of each other, so on kinds the fit never saw the judged precision of d stays below its target at d>=2 (35B decode 36, 30, 30 % at the 50 % target for d=2, 3, 4, against 56, 58, 48 % for plain c); compare rows by the picked column, not by the target:

| d | 50% | 35% | 20% |
|---|---|---|---|
| 1 | G 54.2/45.5/4.8; P 81.9/46.7/58.0 | G 63.9/33.3/9.5; P 87.9/32.5/113.1 | G 74.9/19.4/22.9; P 93.2/18.6/253.5 |
| 2 | G 38.1/36.0/4.7; P 68.9/41.7/57.5 | G 45.8/27.0/8.6; P 76.3/29.0/111.8 | G 56.1/16.1/20.4; P 84.2/16.5/254.4 |
| 3 | G 30.5/30.1/4.8; P 61.5/38.2/57.9 | G 37.3/21.7/9.1; P 69.7/25.7/117.1 | G 46.4/13.2/20.7; P 78.6/14.6/267.9 |
| 4 | G 25.2/29.9/3.9; P 54.8/35.9/55.3 | G 31.6/20.4/8.2; P 63.0/24.6/109.0 | G 40.1/12.1/19.3; P 72.4/13.9/253.8 |

Pairs kept (d): d=1: 26/38, d=2: 28/37, d=3: 33/36, d=4: 31/35.
Correction files for kept d pairs: dense f32 247 MB; rank 16 factored 17.4 MB; rank 64 factored 69.6 MB.

## Qwen3.8-Flash-Next IQ2_XS

Generated rows (decode) lead: K = 10 named, all judging texts pooled (share of missing picks named / share of named cold experts picked, %):

| d | a | c | d | f64 | untrained recall | untrained precision |
|---|---|---|---|---|---|---|
| 1 | 44.4/20.6 | 59.0/42.3 | 62.7/49.4 | 62.2/48.6 | 80 % | 75 % |
| 2 | 36.1/12.6 | 47.6/23.2 | 51.7/28.5 | 51.0/27.7 | 74 % | 67 % |
| 3 | 31.3/9.6 | 40.2/14.5 | 45.6/19.9 | 45.0/19.0 | 62 % | 48 % |
| 4 | 30.6/8.8 | 34.9/10.1 | 40.9/14.6 | 40.1/14.0 | 42 % | 23 % |

By kind, retained d, K = 10 named (G named/picked %, then P named/picked %):

| d | chat | code | german | maths | prose | tool |
|---|---|---|---|---|---|---|
| 1 | G 73.1/62.9; P 75.3/69.6 | G 67.2/55.5; P 73.7/68.6 | G 58.2/41.7; P 75.0/64.8 | G 62.0/48.5; P 71.1/64.3 | G 57.7/44.4; P 75.5/69.6 | G 53.9/42.3; P 75.9/71.9 |
| 2 | G 62.8/45.3; P 66.2/54.5 | G 56.1/39.0; P 64.5/55.9 | G 46.3/17.9; P 66.7/43.4 | G 52.5/29.2; P 62.0/48.7 | G 45.9/23.7; P 67.4/51.1 | G 42.2/23.5; P 67.7/58.2 |
| 3 | G 56.5/36.4; P 59.6/46.3 | G 50.2/31.2; P 58.1/48.8 | G 41.3/10.8; P 62.0/33.0 | G 46.4/21.1; P 56.5/40.3 | G 38.8/15.9; P 62.0/42.1 | G 36.2/16.0; P 62.1/48.9 |
| 4 | G 52.5/29.1; P 54.0/38.9 | G 45.9/25.0; P 53.3/42.8 | G 35.7/7.2; P 57.1/25.6 | G 42.7/16.6; P 51.8/34.3 | G 33.4/11.0; P 56.8/34.0 | G 30.6/10.8; P 57.5/41.2 |

Prompt rows second (a prompt reads an expert once for many rows): K = 10 named, all judging texts pooled (share of missing picks named / share of named cold experts picked, %):

| d | a | c | d | f64 | untrained recall | untrained precision |
|---|---|---|---|---|---|---|
| 1 | 57.2/40.6 | 70.9/62.2 | 74.3/68.2 | 73.6/67.5 | 80 % | 78 % |
| 2 | 49.0/29.1 | 60.9/43.6 | 65.6/52.3 | 64.8/51.4 | 72 % | 63 % |
| 3 | 45.0/25.7 | 53.3/33.2 | 59.8/43.4 | 58.8/42.2 | 56 % | 42 % |
| 4 | 42.5/23.4 | 46.8/25.9 | 54.8/36.2 | 53.6/34.9 | 35 % | 19 % |

Margin curve of retained d: bar from out-of-fold fitting logits, prompt and generated apart; cell is G named % / picked % / wasted MB per token; P likewise (target precision 50, 35, 20 %). The bars are out of fold, but the two fitting texts of a kind are folds of each other, so on kinds the fit never saw the judged precision of d stays below its target at d>=2 (35B decode 36, 30, 30 % at the 50 % target for d=2, 3, 4, against 56, 58, 48 % for plain c); compare rows by the picked column, not by the target:

| d | 50% | 35% | 20% |
|---|---|---|---|
| 1 | G 60.0/52.7/14.5; P 88.3/39.9/109.7 | G 70.7/38.6/30.1; P 93.4/25.3/227.0 | G 81.7/22.9/73.4; P 96.9/13.0/533.7 |
| 2 | G 39.0/48.3/10.8; P 76.1/37.0/103.1 | G 49.5/35.1/23.5; P 84.1/23.4/219.0 | G 63.6/20.9/61.4; P 91.0/12.0/528.3 |
| 3 | G 29.0/42.6/10.0; P 66.5/34.1/100.9 | G 37.7/31.7/20.7; P 75.3/21.6/214.0 | G 49.8/19.4/52.3; P 84.4/11.3/519.6 |
| 4 | G 22.6/41.0/8.3; P 57.2/32.5/91.7 | G 29.0/30.3/16.8; P 66.9/20.6/197.3 | G 39.5/18.2/44.2; P 77.4/10.7/491.6 |

Pairs kept (d): d=1: 33/46, d=2: 36/45, d=3: 40/44, d=4: 38/43.
Correction files for kept d pairs: dense f32 771 MB; rank 16 factored 28.9 MB; rank 64 factored 115.6 MB.

## Method

- Models: Qwen4-35B-A3B Q6_K (40 layers plus the file's MTP block, 256 experts, 8 picked, experts 2.30-2.58 MB) and Qwen3.8-Flash-Next IQ2_XS (48 layers, 512 experts, 10 picked, experts 1.18-1.51 MB), one RTX 4070 12 GB, `--ram-gib 8`.
- Cold picks: the share of picks that no tier held, prompt / generated, is 8.96 / 1.29 % on 35B (151659 of 1693120 and 26335 of 2038720) and 12.88 / 3.93 % on Flash-Next (318920 of 2476320 and 103092 of 2620320); by slot 35B has 38.0 % VRAM, 26.3 % RAM and 35.7 % drive, Flash-Next 22.6 / 19.5 / 57.9 %.
- Texts: Twelve of 400 prompt tokens and up to 800 generated each (record stops at end of generation, so some produce fewer generated rows). Fit (six, from this repository's public docs, code and tool commands): two each of English prose (`README.md`, `docs/dev/studies/moe-offload-survey.md`), code (`crates/model/tools/prefetch/routes_predict.py`, `crates/model/src/qwen4exp/synthetic.rs`) and tool transcripts (`docs/user/{features,quickstart,compared}.md`; `crates/tokenizer/src/{lib,chat}.rs`). Judge (six): prose (`Origin of Species`, Gutenberg 2009, introduction), code (Python 3.14 stdlib `argparse.py`), shell transcript (commands on Shakespeare's Sonnets, Gutenberg 1041), and three kinds the fit never saw: a hand-made travel chat with tool schema and JSON calls, German prose (German Wikipedia "Alpen" extract), worked maths (hand-made step by step). No prompts or logs of the owner were used.
- Candidates: a is the router of T on the input the router of L = T-d read; b is the middle residual of L through T's ffn stream mixer; c is b with L's shared expert written into the residual first; d is c with a ridge correction from its input m to real-minus-guess logits (matrix added to a copy of the router); e is d on b's input; f16 and f64 cut d to rank 16 and 64.
- Fit and gate: ridge strength is chosen per pair by leave-one-text-out over the six fitting texts (1e-3 to 1e3 times mean diagonal XtX, steps of 10); a pair uses its correction only if on every fitting text held out its out-of-fold logits name strictly more cold picks at K and do not lower the share of named cold experts picked (kept d pairs: 35B 26/38, 28/37, 33/36, 31/35; Flash-Next 33/46, 36/45, 40/44, 38/43; when not kept, d/f16/f64 show c and e shows b).
- Bars: bars come from out-of-fold fitting logits, prompt bars from prompt fitting rows and generated bars from generated fitting rows, and f16/f64 from factors refitted in each fold; the bar is the last place on the sorted-margin curve where precision still reaches the target. The leave-one-text-out folds are not leave-one-kind-out.
- Judging: only judging texts, generated rows lead, prompt and generated never pooled, each kind apart. Real logits' first K differ from recorded picks in at most 24 of 11662 rows on any 35B layer (0.21 %) and 2 of 10618 on Flash-Next (0.02 %). Layer files here came from a numpy transcription of the reference mixer/shared math from dumped weights, checked against `qwen4exp_predict export` on layer 20 of both models (relative error <= 2.5e-7; same pick mismatches); the committed export uses all threads by default but its scalar f64 reference takes about 15-50 s per text and layer, hours per model. Credit: the idea is TokenWing (https://github.com/runmyai/tokenwing) and Strata-HotRod (https://github.com/sangharshadhyeta/Strata-HotRod); no code was ported.

## What a read costs

- Demand on decode: 4.13 cold picks a token, 10.2 MB on 35B (all twelve recordings; the six judging texts alone have 3.0 and 18.9 cold picks a token) and 18.9, 27.1 MB on Flash-Next, at the model's mean expert bytes.
- Token time: 10 ms on 35B, assuming 0.25 ms a layer (assumption; not measured here) for 40 layers, and 33.6 ms on Flash-Next, 0.7 ms a layer from `prefetch.md`'s 0.69 ms on a 4060 Ti with UD-Q4 (not this 4070 and IQ2_XS), for 48 layers.
- Spare: 2 GB/s (`prefetch.md`: 1.99 GB/s with two or more reads in flight, 1.53 with one) gives 20 MB a token on 35B, 9.8 MB left after demand, and 67.2 / 40.1 MB on Flash-Next; 7 GB/s (assumption) gives 70 / 59.9 and 235.2 / 208.1 MB.
- Waste: at the 50, 35 and 20 % margin bars, unused reads on decode cost 3.9-4.8, 8.2-9.5 and 19.3-22.9 MB a token on 35B and 8.3-14.5, 16.8-30.1 and 44.2-73.4 MB on Flash-Next; the first two fit the 2 GB/s spare, the 20 % bar only fits 7 GB/s.
- Queueing and prompt: several missing picks can fall in one layer; with n reads in flight the last returns after n read times, so the lead must cover the queue, not one read; average cold picks a layer are 0.10 (35B) and 0.39 (Flash-Next) in decode, 0.72 and 1.29 in prompt. Prompt rows read an expert once for many rows, so the prompt MB/token column overstates bytes.

## How to repeat it

```sh
tag=35b; M=Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf  # Flash-Next: tag=flash, T=2..47
for t in fit-prose-a fit-prose-b fit-code-a fit-code-b fit-tool-a fit-tool-b judge-prose judge-code judge-tool judge-chat judge-german judge-maths; do qwen4exp_predict record --model "$M" --out rec/$tag --text-file texts/$t.txt --prompt 400 --generate 800 --ram-gib 8 --devices 0; done
for T in $(seq 2 39); do
  qwen4exp_predict export --model "$M" --out rec/$tag/export --layer $T --in "$(ls rec/$tag/fit-*.q4hid | paste -sd,),$(ls rec/$tag/judge-*.q4hid | paste -sd,)" && python3 crates/model/tools/prefetch/router_fit.py rec/$tag/export/layer-$(printf %02d $T) --out results2/$tag/layer-$(printf %02d $T).json --workers 8 && rm -rf rec/$tag/export/layer-$(printf %02d $T)
done
python3 crates/model/tools/prefetch/router_tables.py --merge results2/$tag --out results2/$tag/summary.json --tables results2/$tag/tables.md --model $tag
```

## What was not measured

No engine speed or gain: no A/B, no prefetch reader, tier snapshots change between recordings and are not Ares's live promotions, bars are per (T, d) pair, no confidence intervals and one judging text per kind, the leave-one-text-out folds are not leave-one-kind-out, a prompt reads an expert once for many rows, the n-gram block of layer 1 is absent from the recorded residual so the middle of layer 1 omits it as `analyze` does, and the tables here come from the numpy export transcription rather than the slow committed Rust export. Other quants, models, several sequences and the engine's own input cost were not measured. The recorded texts are public repository and tool text; no prompts or logs of the owner were used.
