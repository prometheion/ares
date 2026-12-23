# Experiments: draft trees

Dated measurements, kept as they were taken. Not kept current: each names its date, build and
machine. The entries of 2026-12-19 and 2026-12-20 name the option `--draft-trees`, which existed
then; the last entry (2026-12-21) is why it was removed and trees are always on, and the 35B
table in it names the option too: its rows were taken on the build `bf7cc238`, the last one that
has it. A later build gives `unknown option '--draft-trees'` and has no switch for chains in the
server (it falls back to chains by itself where a step has no room for a tree); to repeat those
rows, build `bf7cc238`. `qwen35_run --no-trees` is still the switch of the example.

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
trade-off rather than a pure improvement on the 27B; the server kept them off unless
`--draft-trees on` was given (until the entry of 2026-12-21 below).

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

## Trees on against off after the fixes of the review: trees are always on (2026-12-21)

Measured on the head `bf7cc238` plus the example's `--engine` output (`8a81a16d`), release build of
the same binary for both modes, exclusive on the GPUs, machine load 2.6 to 7.0 at the start of
each run. The earlier entries had losing prompts (English and rewrite) at the time of the
review's findings 1 and 4 (the register growth of the chain kernels, the acceptance counts of a
tree); after those fixes the losses are gone.

**Qwen3.8-27B `UD-Q4_K_S`** (production's split 0.625 / 0.375, `--kv q5`, the German/English
draft vocabulary), `qwen35_run --engine 8`, fast products, 384 tokens, seven prompts (German,
English, code, a rewrite, and a second German, English and code prompt), each pair is trees on
then `--no-trees`, 9 pairs per cell for MTP and DFlash2 and 3 for both together. Mean decode
tokens a second, trees against chains:

| Drafter | german | english | code | rewrite | german2 | english2 | code2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MTP block | +0.5 % | +1.1 % | +2.7 % | -7.9 % (median pair -0.5 %) | +2.7 % | +1.5 % | +14.9 % |
| DFlash2 Q4_K_M | +3.0 % | +3.5 % | -0.1 % | -4.2 % (median pair +0.1 %) | +1.8 % | +4.7 % | -0.7 % |
| both | -0.1 % | +3.4 % | +7.5 % | +12.6 % | +4.1 % | +4.8 % | +14.1 % |

- Within noise or faster in every cell except the two means of the copy-heavy rewrite for MTP and
  DFlash2. That prompt runs in two modes with chains alone as well (88 to 93 tokens a second, or
  130 to 149, depending on whether the engine takes the n-gram drafter's 7-token chains from the
  start): the medians of the pairs are -0.5 % and +0.1 %, and the share of low-mode runs does not
  differ between trees and chains at 9 runs a cell (Fisher p about 0.6). In the low mode trees took
  fewer steps (DFlash2 92 to 96 against 101 to 102).
- With exact products (`--precision exact`, 128 tokens, four prompts) the text with trees is token
  for token the text of `--no-trees`, for MTP and for DFlash2; branched paths ran (4 to 17 of 9
  to 36 tree windows).
- Four sequences at once (`--concurrent 4`, exact products, 384 tokens): some answers differ from
  the text of the same prompt alone, with trees, without them and with no model drafter at all,
  and on main as well, so batch composition changes the exact products and trees are not the cause.

**Qwen4-35B-A3B-Uncensored-AD-IQ4_XS with its MTP block** (tensor split, `--parallel 1 --kv q8
--ram 14G --context 8192`), the server, 128 tokens, aggregate decode tokens a second over two sets
of four prompts, three rounds each:

| | set A | set B |
| --- | --- | --- |
| main | 112.1 | 124.0 |
| `bf7cc238`, `--draft-trees off` (chains) | 112.8 | 126.4 |
| `bf7cc238`, `--draft-trees on` (trees) | 111.7 | 123.1 |

Trees on against off: -1 % and -3 %, within noise. The chain path of the branch against main:
+1 % and +2 %. Trees add 6.0 MiB of branch state and 320 KiB of K/V on the RTX 4070 and nothing
on the RTX 3060's ledger; VRAM after warm-up 11 668 MiB with trees against 11 662 without.

The scheduler prices a tree and the greedy chain of the same pass in one currency and takes the
tree only where it is worth more, so on these measurements trees never lose; by the rule of
`AGENTS.md` (a pure improvement is on, with no option) `--draft-trees` is removed and the server
always offers trees. `qwen35_run --no-trees` stays as a measurement switch of the example.

**Flash-Next with experts outside VRAM** (2026-12-21, after the review of the removal, build
`68354894` and the tests below). Trees are now on for a Flash-Next server, whose experts live in
the tiers of VRAM, RAM and the SSD; the tables above are from the 27B and the 35B only. Checked
for correct output, not for speed:

- `qwen4exp_runtime`, `flash_next_writes_with_drafts_what_it_writes_without`, the real model
  `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS` with its MTP block on the RTX 4070 and the RTX 3060,
  every miss uploaded, trees on (the model crates' default): 64 and 48 tokens, 98 draft rows of
  which 59 accepted, 9 tree windows in 33 steps of the block, and the reply is the reply without
  drafts (greedy and sampled). The store counted 127 100 expert picks, 116 997 hits, 237 misses
  from the RAM tier and 9 672 from the file, 10 103 uploads and 1 362 guessed reads. The load
  average was 15 to 33 (other agents' builds).
- The server on the same model (`real_flash_next`, two cards, `--ram 8G`, MTP block): the
  drafts test answers as the reference does, 160 drafts verified and 87 accepted, the log of the
  warm-up says 2 % of the picks found their expert in VRAM; the long-prompt test (about 38 000
  tokens twice, four sequences) passes, the second time 38 458 of 38 459 prompt tokens from the
  cache.
- A made-up mixture with experts beyond VRAM (`an_mtp_tree_in_a_mixture_verifies_like_a_chain_with_experts_beyond_vram`):
  304 of its 384 expert slots in VRAM, every miss uploaded, 22 123 picks, 17 993 hits, 2 891
  misses from RAM and 1 199 from the file, 188 tree windows; the drafts change no token of a
  greedy answer (three runs, the same hits and tree windows).

Not measured: trees against chains on Flash-Next. Each tree window can route its nodes to experts
that only RAM or the SSD holds, and the store reads ahead the experts the drafted nodes pick in the
first layers (guessed reads above; the read ahead runs for chains too while `trees` is on, so the
counter does not tell the two apart). Whether trees pay on that path is open: measure it with
alternating runs on the server before a claim of speed is made for Flash-Next. The server has no
switch for chains now; build `bf7cc238` for its `--draft-trees off`, or use `qwen35_run
--no-trees` on a model it can load.

## A branch of a tree cut as the row alone: plain and streamed agree again (2026-12-22, #457)

Since the trees, `real_drafts` failed on main: the same greedy request asked plain and then
streamed gave other tokens on the 27B (IQ2_XXS with its MTP block, one card; the glimmer-trees
lane's runs of 2026-12-21: hashes `3e1844f7` against `e5def52f` for the English question at
160 tokens, `c40d1a3b` against `9837ffac` for the Rust question at 300). Which shape a step
verifies (a tree, a chain, no drafts) is chosen from measured prices and the acceptance the
server has learnt, so two requests verify other shapes; the reply must not depend on it.

The cause was the attention planner: a node of a branch, whose ancestors' cells are not the cells
before its own, was cut into pieces by the ranges it reads, while the row alone at the position of
its depth is cut by its cells, and the pieces' partial states merge in rounded sums. Both
planners now cut a tree row as the row alone (`Planner::tree_pieces`); the planner test of a
branch fails with the old cut ("swap None": other pieces).

Branch `fix/determinism` at `8a43d353` (debug test build), CUDA, 2026-12-22 02:00 to 02:08,
load 1.4 to 5.4: `real_drafts` 5 of 5 (436 s), among them
`the_reply_with_drafts_is_the_reply_without` (one card, then both cards in a tensor split,
greedy and sampled, three questions) and the DFlash test on both cards.

A probe that asks each of the three questions three times plain and three times streamed on one
server (one card, 300 tokens) gave one hash per question on main and on the branch alike: after
the first request the n-gram drafter knows the reply, the steps verify long chains that are
accepted whole (129 to 130 drafts proposed and accepted against 92 accepted of 129 at the first
request), and the shapes of the failing requests do not come up. The suite is the check.

A first load of the suite's servers on an empty data directory measures the MTP block as it is,
in Q4 and in Q2 to choose what is kept (97 s for the IQ2_XXS file, 173 s for Q4_K_S on two
cards, on the loaded machine), and logs nothing for longer than the suite's minute per line: the
suite fails at the load. A start of each server once with the suite's data directory, without
the limit, keeps the choice for the suite's loads.

## A tree across the position where a tile leaves the exact cells (2026-12-22, #469)

With K or V in `q7` to `q4`, a node of a tree past that position read the tile from the exact pool
at the number of the tile's page (why, and the rule since:
[kernels.md](../architecture/kernels.md), "Entries"). The 27B (`Qwen3.8-27B-UD-Q4_K_S`, `--kv q5`,
its MTP block, an RTX 4070 and an RTX 3060 split by tensor), prompts of 1.5K to 2K tokens and 300
tokens greedy, rounds in which the engine failed:

| Requests at once | Before | After |
| --- | --- | --- |
| 1 | 7 of 24 | 0 of 24 |
| 2 | 2 of 6 | 0 of 16 |
| 4 | 6 of 11 | 0 of 18 |
| 8 | 7 of 12 | 0 of 14 |
| a 16K prompt beside two running replies | 6 of 11 | 0 of 18 |

- One binary with the fix behind a switch, 1 request, off, on, off, on: 14 of 28 rounds failed with
  it off and none of 28 with it on. Of the 15 steps in which a node read such a tile, 14 failed;
  in the other one the page's number lay inside the pool. The row the sampler named was always
  the first such node.
- `9c00cf1a`, the commit before the trees (#437): 0 of 14. `d2230d31`, the trees: 7 of 14.
- Without the fix, chains only and `--kv q8` (no exact entries): 0 of 14 each. A split by layers
  4 of 14, one card (IQ2_XXS) 2 of 14; with it none.
- It can be a wrong value and no failure: in the device test the attention output of such a node
  is off by 77 %, and on Vulkan (one RTX 4070, IQ2_XXS) 6 steps of the unfixed build's 14 rounds
  held such a node, with page numbers far past the pool's 9 slots, and none failed.
- Decode speed, old, new, old, new, alone on the machine (load 1.3 to 3.7), over the rounds that
  did not fail: 93.9, 94.4, 93.6 and 95.2 tokens/s at 1 request (the median request); 84.1, 89.9,
  86.9 (one round) and 89.1 tokens/s for 4 requests together.

The numbers before at 2 and 8 requests and at 16K are the report's; the others were measured for
the fix.
