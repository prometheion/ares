# Experiments: draft trees

Dated measurements, kept as they were taken. Not kept current: each names its date, build and
machine.

## Draft trees against chains on Qwen3.8-27B (2026-12-19)

Measured on Qwen3.8-27B `UD-Q4_K_S`, tensor split 0.625 / 0.375 over an RTX 4070 and an RTX
3060, `qwen35_run --engine 8`, greedy, 48 tokens per prompt, alternating tree runs and chain runs
of the same binary (`--no-trees` pauses trees) on the same prompts:

- **DFlash2 Q4_K_M** (two alternating rounds, German/English/code/rewrite): trees cut the German
  prompt from **27 to 21 steps** in both rounds (65 to 74 tokens/s at 21 vs 31 steps), while
  chains stayed ahead on English, code and copy-heavy rewrite (average 125 vs 110 tokens/s; 128
  tree steps vs 131 chain steps over the four prompts across both rounds).
- **MTP block** (one clean alternating pair, seven prompts): 121 tree steps against 120 chain
  steps (average 104 vs 106 tokens/s). Trees won English 15 vs 16, code 15 vs 16 and `german2`
  19 vs 20, tied German 21 and `code2` 12, and lost rewrite 20 vs 17 and `english2` 19 vs 18.
  (A second pair was excluded because unrelated host builds pushed load average to about 41.)
- **N-gram drafter alone** (a temporary measurement build with the model drafters paused, two
  alternating rounds, German/English/code/rewrite): both shapes took 133 steps; the tree saved one step on
  code (27 vs 28), lost one on rewrite (45 vs 44) and tied the others.

The measurements above are dense Qwen3.8-27B only. A mixture alternation and the load/unload and
per-device VRAM numbers remain to be recorded.

## Draft trees against chains on the 27B after the review fixes (2026-12-20)

Measured on Qwen3.8-27B `UD-Q4_K_S`, tensor split 0.625 / 0.375 over an RTX 4070 and an RTX
3060, `qwen35_run --engine 8` with the DFlash2 Q4_K_M drafter and the draft vocabulary, greedy,
48 tokens per prompt, alternating chain and tree runs of the same binary on the same four
prompts. Load averages before the runs: 0.41 for chains, 0.74 for trees; other work was absent
from the cards but still building on the host.

| Prompt | Chains steps (tok/s) | Trees steps (tok/s) |
| --- | --- | --- |
| german | 18 (80.8) | 14 (104.8) |
| english | 11 (140.7) | 12 (125.4) |
| code | 14 (108.6) | 12 (127.0) |
| rewrite | 11 (134.9) | 12 (118.3) |

Trees win on the German prompt and on code here, and lose on English and the rewrite; an
earlier tree run under higher host load took 16, 14, 15 and 13 steps on the same prompts
(89.7, 109.1, 100.4 and 110.5 tokens/s), while chains took 18, 11, 14 and 11 (80.8, 140.7,
108.6 and 134.9). The scheduler's choice depends on the measured step prices, so trees are a
trade-off rather than a pure improvement on the 27B; the server keeps them off unless
`--draft-trees on` is given.

Load, unload and VRAM at the same settings (`RES engine: loaded in` and `RES unload` lines):
chains loaded in 9.1 s and unloaded in 0.24 s, with device 0 (RTX 4070) taking 11040 MiB and
device 1 (RTX 3060) 5608 MiB. Trees loaded in 9.1 s and unloaded in 0.24 s, taking 11100 MiB
and 5618 MiB: the tree-only ledger lines were 13.12 MiB and 7.88 MiB of recurrent branch state
and 1.25 MiB and 0.75 MiB of K/V kept for tree commits. `--no-trees` allocates none of those
and runs no tree kernel.

### Mixture check (2026-12-20)

Qwen4-35B-A3B-Uncensored-AD-IQ4_XS with the MTP block, tensor split over the RTX 4070 and RTX
3060, `ares` server, one sequence, greedy 48 tokens, via `/v1/completions`:

- English prompt, chains (`--draft-trees off`): 48 tokens in 344 ms (136.6 tok/s), 35 drafts
  proposed and 25 accepted. Trees (`--draft-trees on`): 48 tokens in 394 ms (119.2 tok/s), 27
  drafts proposed and 20 accepted; the greedy text matched the chain run.
- German prompt, chains: 48 tokens in 535 ms (87.9 tok/s), 5 drafts proposed and none accepted.
  Trees: 48 tokens in 406 ms (115.6 tok/s), 28 proposed and 19 accepted. A second pair gave 91.8
  and 89.8 tok/s, and the greedy text differed between runs even with trees off (Fast products
  with different row counts at near ties), so this pair is only an indication, not a clean
  alternation.

The server loaded the 35B in 3.3 s with the saved role split (11.0 s on the first load, plus
12.5 s warm-up and 1.1 s step pricing), taking 11.20 GiB on the RTX 4070 and 11.27 GiB on the
RTX 3060, and stopped in 0.65 s. With trees on, the RTX 4070's ledger added `qwen4exp tree
branch state` 6.0 MiB and `qwen4exp attention layers: K/V of draft trees` 320.0 KiB; with
`--draft-trees off` neither reservation is made.
