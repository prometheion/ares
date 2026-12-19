# Experiments: LoRA adapters

Dated measurements for the LoRA adapter feature (PR #443): load, unload, VRAM and the cost of a
loaded adapter that is unused or active. How the adapters work is in
["LoRA adapters"](../architecture/weights.md#lora-adapters).

## Qwen3.8-27B with rank-16 and rank-64 adapters (2026-12-19)

**Machine and model.** The development machine's RTX 4070 (device 0) and RTX 3060 (device 1),
31 GiB of RAM, other agents building and running beside this (`load average` 2.3 to 3.6 at the
measured starts, MemAvailable about 24 GiB). Qwen3.8-27B-UD-Q4_K_S on both cards with
`--devices 0,1 --split tensor --shares 0.625,0.375 --context 32768 --max-rows` default 512,
`Precision::Fast`, measured layouts. The adapter files were synthetic F32 GGUF LoRA files for
400 projection pairs of the 64 non-MTP layers: the 48 recurrent layers' `attn_qkv`, `attn_gate`,
`ssm_out`, `ffn_gate`, `ffn_up` and `ffn_down`, and the 16 attention layers' `q`, `k`, `v`,
`output`, `ffn_gate`, `ffn_up` and `ffn_down`. The rank-16 file is 416 MiB (415 MiB of f32
values) and the rank-64 file 1661 MiB (1660 MiB). The MTP layer, head and embedding were not
adapted.

Each run was the release `qwen35_run` example:

```sh
qwen35_run Qwen3.8-27B-UD-Q4_K_S.gguf --devices 0,1 --split tensor --shares 0.625,0.375 \
  --context 32768 --text /var/tmp/ares-kernels/corpus.md --decode-at 1000 --decode-steps 96 \
  --prefill 2048 --no-profile [--lora-scaled ADAPTER:SCALE]
```

The runs alternated base, adapter loaded with scale 0 (unused), base again, unused again, then
unused and active (scale 1) in turn for each rank. Each decode step is the median of 96 steps at
context 1000; prompts are the second pass of 2048 tokens in steps of 512 rows.

| Adapter, scale | Prompt, tokens/s | Decode step, ms | Decode, tokens/s | Decode vs base |
| --- | --- | --- | --- | --- |
| none (base) | 1409-1417 | 26.37-26.40 | 37.9 | |
| rank 16, scale 0 (unused) | 1406-1417 | 26.35-26.40 | 37.9 | within noise |
| rank 16, scale 1 (active) | 1063-1067 | 38.94-38.96 | 25.7 | +12.6 ms (+48 %) |
| rank 64, scale 0 (unused) | 1403-1410 | 26.30-26.41 | 37.9-38.0 | within noise |
| rank 64, scale 1 (active) | 659 | 70.67-70.72 | 14.1-14.2 | +44.3 ms (+168 %) |

**Memory, load and unload.** The device figures are from `RES device` and `RES ledger` after
load; "all VRAM" includes scratch, recurrent state, step record and the rest, not only weights.
The load time is `RES load`, including adapter dequantization and upload, weight upload and the
load-time layout probes; unload is `RES unload`.

| Adapter | Weights, dev 0 + dev 1, MiB | All VRAM, dev 0 + dev 1, MiB | Load, s | Unload, s |
| --- | --- | --- | --- | --- |
| none (base) | 8615 + 5176 = 13 791 | 9630 + 5822 = 15 452 | 6.9 warm (16.3 first, cold cache) | 0.12-0.22 |
| rank 16 | 8921 + 5410 = 14 331 (+540) | 9936 + 6054 = 15 990 (+538) | 7.1-7.2 warm (16.6 cold) | 0.16-0.27 |
| rank 64 | 9840 + 6111 = 15 951 (+2160) | 10 856 + 6756 = 17 612 (+2160) | 11.5 best (17.1-19.1 on the busier cache) | 0.18-0.25 |

The adapter files hold 415 and 1660 MiB of f32 values, but the tensor split places 540 and
2160 MiB in the device arenas: a projection cut by output rows keeps the whole `A` on both
devices and splits `B`, while one cut by input columns keeps the whole `B` and splits `A`, so
one side is duplicated across the two cards (about 1.30 times the file's f32 bytes). The rank-64
adapter leaves device 0 with 937 MiB free at this context. Load time follows the drive and page
cache more than the adapter (base loads ranged from 6.9 to 16.3 s for the same weights); the
warm adapter overhead is about 0.2-0.3 s at rank 16 and about 4.6 s at rank 64, of which the
rank-64 upload alone took 4.1 s instead of 2.1 s. Unload stays under 0.3 s either way.

**What the numbers say.**

- A loaded adapter whose scales are all zero now costs no measurable decode or prompt time:
  every unused run lies within 0.1 ms a step (0.4 %) of base and the prompt rate is equal. The host skips the
  low-rank kernels for zero-scale adapters, and the f32 SwiGLU activation and the tensor split's
  extra norm fallback are also gated on an active adapter rather than merely a bound one. What
  remains is its VRAM and the step record's scales.
- An active adapter on all 400 projections is expensive at the current kernels: rank 16 adds
  12.6 ms to a 26.4 ms decode step and cuts prompt speed by 25 %; rank 64 adds 44.3 ms and cuts
  prompt speed by 53 %. The cost grows almost linearly with the rank (4 times the adapter values
  give 3.5 times the decode cost), which fits the adapter matrices being read per row and per
  step in many small kernels: `lora_rank` is one block per row and `lora_add` reads `B` for every
  row of a prompt. Stacking adapters per matrix, a more parallel rank kernel and a row-tiled
  `lora_add` would attack these, and are not part of this PR.
- The mixture-only trade-offs (an adapted stream mixer reads through the chain of separate
  kernels, and a tensor split with an adapted mixer is refused; an adapted shared-expert down
  projection leaves the #265 fused decode path) were not measured on a real 35B here: the local
  Q4_K_XL files named by the model cache were not present on the measurement day. The synthetic
  mixture reference test checks their output against merged weights, not their speed.

The complete logs of these runs are in `/var/tmp/ares-review443/measure/` on the development
machine.
