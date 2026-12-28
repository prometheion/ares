# Sampling

A request sets what the model's logits go through before a token is drawn, and may ask for the
probabilities of what was drawn. All of it runs on the device: `ares-cuda`
(`kernels/sampler_*.cuh`) and `ares-vulkan` (`shaders/sample_*.comp`, see [Vulkan](vulkan.md)).

`ares-sampler` defines it and has no device in it:

| Part | What |
| --- | --- |
| `SampleParams`, `SampleRow` | the settings of a row |
| `arith` | the arithmetic every backend repeats operation by operation |
| `sample_reference` | the pick of one row, written from its definitions |
| `penalties` | the corrections the host works out |

Every kernel test compares the records the kernels write with the reference, bit for bit, on
both backends.

Grammars, schemas and the tools' rule, which reach the sampler as masks, are in
[Structured output](structured-output.md).

## What a row carries

Each wanted row of a step has a sampler row in the step record: 128 bytes with the position, the
seed, the stages of its program and their settings, where its corrections and mask are, and what
it reports. It may have corrections (16 bytes each, at most 4096 a row) and a mask (a bit per
token). The logits are corrected in place before anything reads them.

A model that drafts for itself on the device picks its drafts from the logits as they are
(`SampleRow::for_draft`): a draft is a guess that the verifying row confirms.

## Corrections

An entry changes one token: `l = l + bias`, then `l = l <= 0 ? l * rep : l / rep` (llama.cpp's
repetition penalty, which lowers a logit on either side of zero), then `l = l - sub`. A token the
mask forbids becomes minus infinity.

The host emits the entries from the row's own path: the prompt and the reply up to the row's input
token, and for a row of a draft window the drafts before it. That is what makes a window pick what
the sequence would pick one token at a time.

| Correction | Rule |
| --- | --- |
| Repetition, presence, frequency penalties | llama.cpp's, over the last `repeat_last_n` tokens of prompt and reply (64 unless set, at most 1024, 0 off). OpenAI counts presence and frequency over generated tokens only; Ares counts the window, as llama-server does |
| DRY | llama.cpp's algorithm: the Z algorithm on the reversed window, and the sequence breakers, found once per list of strings by a pass over the vocabulary's text. Same defaults (multiplier 0, base 1.75, allowed length 2, window 64, breakers `\n : " *`). The penalty goes into `sub`, so it is subtracted after the repetition penalty has scaled the logit, where llama.cpp subtracts twice; the difference is one rounding |
| Logit bias | a token and a number, `false` for never, or a text whose every token gets the bias |
| `ignore_eos` | bans the end tokens, except on a row whose rule (grammar, schema, the tools' rule) allows nothing but the end: a whole reply ends there with `stop`, not with an error |

**Corrections and model drafts.** Penalties and DRY depend on the path. The model's chain is made
on the device while the step runs, so the host cannot correct a chain link for drafts it does not
have. The chain therefore runs in a step of its own, and the round that verifies it corrects each
row for its path ([Speculation](speculation.md)). A mask is in the same position only while its
rule binds ([Structured output](structured-output.md#drafts)).

## The chain

A sampled row starts with the set of every token with a finite logit, ordered by distance below
the best logit. A token's *key* is the bits of that distance, which order like it. The row's
program is a list of at most 16 stages. Each cuts the set to the keys from `lo` to `hi`, or scales
the temperature `T` the logits are read at. Below, `x` is the distance below the set's best token
divided by `T`; a token's probability within the set is `exp(-x)` over the sum of that.

| Stage | Keeps | Found on the device by |
| --- | --- | --- |
| top-n-sigma `n` | `d <= n * sigma`, sigma the standard deviation of the distances `d` of the set | sums of `d` and `d^2` as integers |
| top-k `k` | the `k` most probable and every token tied with the last | radix descent over the keys, by count |
| typical `p` | the tokens within the smallest radius of `x` around the mean of `x` (weighted by probability) that holds more than `p` | sums, then a descent over the radii by weight, then the least and greatest key inside |
| top-p `p` | the most probable that hold at least `p` of the set | radix descent by weight |
| min-p `p` | at least `p` times as probable as the best of the set | one threshold, no pass |
| XTC `prob`, `thr` | with probability `prob`: removes the tokens more probable than the least probable that has `thr` or more, if there are two | a draw, sums, a scan |
| temperature `t` | sets `T = t * T`; a `t` below 1e-6 keeps the tokens tied for the best | arithmetic; a dynamic temperature (range `r`, exponent `e`) first sums the entropy `H` of the set and takes `t` between `max(0, t-r)` and `t+r` by `(H / ln n)^e` |
| mirostat 2 | the tokens whose surprise `-log2 p` is at most `mu`, or the best | sums, then a search of the key |
| mirostat 1 | the top-`k` of the `k` that the hundred most probable tokens and `mu` imply | descent for the hundredth key, a gather of the keys below it, arithmetic, descent for `k` |

- The program's order is the request's `samplers`; the default is llama.cpp's (penalties, DRY,
  top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature).
- A stage not listed is not applied; one listed twice is applied twice. A stage whose setting
  switches it off is left out.
- Penalties and DRY correct the logits, so they come first or not at all.
- Mirostat replaces the chain, as in llama.cpp, which then applies neither penalties nor DRY. The
  logit bias applies to every chain.

**The pick** is the token of the final set with the largest `logit / T + noise`, the noise being
Gumbel of (seed, position, token). A row with temperature 0 (and no dynamic temperature or
mirostat) takes the most probable token of the corrected logits, the lower token on a tie, whatever
the stages are.

**Where this differs from llama.cpp:**

- Tokens tied at a cut are all kept (llama.cpp keeps the first in its sort order).
- The random numbers are not llama.cpp's, so a seed gives the same text every time here, not the
  text llama.cpp gives.
- Temperature 0 takes the best token even where an earlier stage would have removed it.
- Probabilities are fixed-point sums, so a cut can fall one token away from llama.cpp's float sums
  when a token sits within 1e-6 of it.
- `min_keep` above 1 is refused (a cut would need the count of the tokens it left).
- Adaptive-p is refused (see [Mirostat and drafts](#mirostat-and-drafts)).
- A window longer than 1024 is refused.

## What a field is when a request leaves it out

In order: the request's value, then the option or preset key if the server has one for that field
(`--temperature`, `--top-p`, ...: see [The defaults of a model's requests](api.md#the-defaults-of-a-models-requests)),
then the main model file's `general.sampling.*` key, else the engine's own. The file keys are
`temp`, `top_k`, `top_p`, `min_p`, `xtc_probability`, `xtc_threshold`, `penalty_last_n` (for
`repeat_last_n`), `penalty_repeat` (for `repeat_penalty`), `mirostat`, `mirostat_tau`,
`mirostat_eta`, and `sequence` (llama.cpp's sampler names separated by `;`, for `samplers`, in an
order that `order_problem` accepts). They are read once into `Defaults::sampling` when the file is
read; a value outside its option's range is left out with a warning naming the key and the value, a
key that is not taken is named once, and the load goes on. Only the main model's file counts, not a
projector's or a drafter's. The load logs one line with what came from the file, and `/props` and
`/v1/models` report the defaults in force. The engine's own values are:

| Field | Engine's own value |
| --- | --- |
| temperature | 0: the most probable token |
| top-k, top-p, min-p, typical, top-n-sigma | none, 1, 0, 1, 0: they cut nothing |
| XTC, dynamic temperature | off (threshold 0.1, exponent 1) |
| repetition, presence, frequency penalties | 1, 0, 0 (off), window 64 |
| DRY | off (multiplier 0, base 1.75, allowed length 2, window 64) |
| mirostat | off (tau 5, eta 0.1 when a request switches it on) |
| order | llama.cpp's |
| seed | a new one for every request |

The engine reads a request whose fields are each a value or open (`ares_api::Sampling`). The
server fills the open fields from the model's defaults before it hands the request over, so the
engine does not know where a value came from.

## Accuracy

Everything summed over tokens is an integer: counts, weights as fixed-point numbers with 40
fractional bits, the entropy term, the sums for the deviation. So the order in which threads,
blocks and devices add does not matter. The exponential and logarithm are polynomials of IEEE
operations, single precision per token and double per row. Cross-device sums split numbers into
limbs of 16 or 20 bits that add exactly as `f32`. That is why the device's records equal the
host's bit for bit.

## Mirostat and drafts

Mirostat's `mu` moves with every token by the probability of the token picked, which a row of a
window cannot know before the row before it is picked. A request with mirostat therefore has
windows of one row; its `mu` is the host's, and the device reports the surprise of each pick.
Adaptive-p has the same dependence and is not built.

## Drafts and the text

Every feature gives the same tokens, text and probabilities with drafts as without (`"draft":
false` is the request to compare with), and a request does not change what other requests in the
same steps get. A row of a draft window has the logits of the row alone, bit for bit, with the
fast kernels too ([Speculation](speculation.md#the-text-with-drafts-is-the-text-without)).

What a row still depends on is the steps that computed its prompt and, past 16 generated rows in a
step, the step's size (rounding, see [Sequence state](sequence-state.md)). Where that shows, a
sampled text can part where two tokens are that close. The tests of requests side by side assert
that the texts agree for a long stretch and that the probabilities agree on it within the model's
error.

| Test | What |
| --- | --- |
| `crates/runtime/tests/gpu.rs`: `every_sampler_feature_gives_the_same_tokens_with_and_without_drafts_on_every_placement`, `requests_with_different_settings_in_one_step_do_not_affect_each_other_on_every_placement` | the synthetic model, whose device part drafts what it has seen the model pick, bit for bit on every placement, with a token rule and with a grammar that ends its reply |
| `crates/runtime/tests/sampling.rs` | the windows' records against the definitions |
| `crates/server/tests/real_sampling.rs` | the 27B with its MTP block on both cards, exact products: texts equal with and without drafts in all 14 settings (437 draft rows verified, 425 right), under two token rules, and for requests side by side |

## Probabilities

A request may ask for the probability of each generated token and of the `top` most probable
alternatives (at most 20), in one of two distributions:

| Distribution | What | Fields |
| --- | --- | --- |
| The model's own (default, as vLLM and llama.cpp) | softmax of the logits as the model gave them, before corrections and chain. The device takes the best twenty and the sum of the weights from the uncorrected logits, and the pick's uncorrected logit from the entry that corrected it | OpenAI's `logprobs`, llama.cpp's `n_probs` |
| After the chain | the probability within the tokens the chain left, at the temperature it ended with. A row that takes the most probable token has the tokens tied for it | llama.cpp's `post_sampling_probs` |

- A probability whose logarithm is below -100 is not reported.
- A token's probabilities go out with its text, once the characters are whole and no stop string
  holds them back.
- A reply that ends at its limit inside a character reports the half character's tokens with the
  last delivery, so it reports as many tokens as it has. One that a stop string cuts does not
  report the string's tokens.

## Request fields

The server reads the fields under the names of the OpenAI API and of llama.cpp's server:

| Field | Also read as |
| --- | --- |
| `temperature`, `top_k`, `top_p`, `min_p`, `top_n_sigma` | |
| `typical_p` | `typical`, `typ_p` |
| `xtc_probability`, `xtc_threshold`, `dynatemp_range`, `dynatemp_exponent` | |
| `mirostat`, `mirostat_tau`, `mirostat_eta` | |
| `repeat_penalty` | `repetition_penalty` |
| `repeat_last_n`, `presence_penalty`, `frequency_penalty` | |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | |
| `logit_bias` | both forms (a map and llama.cpp's list) |
| `ignore_eos`, `seed`, `stop` | |
| `samplers` | names or letters |
| `n` | `n_cmpl` |
| `max_tokens` | `max_completion_tokens`, `n_predict` |
| probabilities | `logprobs` and `top_logprobs` (chat); `logprobs` (completions, OpenAI's older form of `tokens` and `top_logprobs`); `n_probs` with `post_sampling_probs` |

`n` completions are `n` requests with the seeds `seed`, `seed + 1`, ...; the engine reads the
prompt once and the other requests start from what it cached.

**Refused, by name:**

- `min_keep` above 1;
- `repeat_last_n` or `dry_penalty_last_n` above 1024 or -1; `dry_allowed_length` above 1024;
- more than 1024 biased tokens, more than 20 alternatives, `n` above 16;
- `adaptive_target`, `adaptive_decay`, the sampler names `infill` and `adaptive_p`;
- a `samplers` list that puts penalties or DRY after a sampler that cuts, names one of them twice,
  or has more than 16 samplers that cut or scale (`SamplerKind::order_problem` in `ares-api`, the
  one rule for requests and for `--samplers`).

Structured output is read from `grammar`, `json_schema` and `response_format`, and tool calls are
held to a grammar the server writes ([Structured output](structured-output.md),
[API](api.md#tool-calls)).

## Cost

What a request pays on the RTX 4070 (RTX 3060), 16 rows of 248 320 logits:

| A row asks for | Device time |
| --- | --- |
| nothing (the most probable token) | the best eight logits of each chunk: 35 to 41 µs (78 to 81) |
| penalties | one more launch |
| a mask | a pass that writes: 22 µs (74) |
| the model's own probabilities | the best twenty and a pass that weighs every token: 44 and 90 µs (101 and 212) |
| top-k 20 with top-p 0.95 | eight passes in all |

For one row a pick is its launches: 3 µs each on the RTX 4070, 5 on the RTX 3060, 22 launches for
top-k with top-p. A kernel that passes over the rows runs within 1.3 to 3 times the time of reading
them.

**How CUDA's kernels are built**, each for the same records bit for bit:

- **The best of a chunk.** A thread reads its 16 logits into registers and finds its own best.
  Threads with the same lane form a column. The eighth best of the 32 columns' bests (the
  twentieth, for probabilities) is a bar that at least eight logits reach, so the best eight of
  the chunk do. The few threads whose best reaches it count how many of them have a better one;
  the at most eight with fewer than eight above them put their logits that reach the bar on one
  list, where each entry finds its place by counting the entries above it. Four barriers, no
  sorted list per thread (which the compiler put into local memory, with 17 barriers and 160
  shuffles a thread). Rows made to be hard (every logit equal, descending, the best tokens all in
  one thread's columns) are in the tests (`rows_whose_best_tokens_crowd_together_equal_the_host`).
- **A thread's logits at once.** The top, histogram, pass and draw kernels read all 16 of a
  thread's logits before using one, so the thread does not wait for memory sixteen times. The mask
  kernel does not: it got slower that way.
- **Histograms of few tokens.** The kernel that decides a level leaves in the row's state how
  many tokens the chosen bin holds (the next level's tokens), and after the last level how many
  the set still has. A row with at most 256 tokens for a histogram adds them to the row's
  histogram directly, with no histogram per chunk; after top-k 20 that is every later level. A
  descent by count (top-k, mirostat 1's hundredth token) holds no weights.
- **The sums of a pass** meet at one barrier.

Tried and not faster: running totals by shuffles in the level decision (35 µs for six levels
either way), and a per-chunk count of the level's tokens before every histogram (dense histograms
5 to 10 % slower).

**Not built:** after the first cut the set is a few dozen tokens, but later levels, passes and the
draw still read every logit. A list of the set's tokens, written at the first cut, would make them
independent of the vocabulary.

<details><summary>Measured 2026-11-12: kernels per pick and per part</summary>

`vk_sampler_bench` (an example of `ares-gpu`) runs both backends on the same card with the same
rows; `the_time_of_a_pick` in `crates/cuda/tests/sampler.rs` prints CUDA's alone. Rows of 248 320
logits; corrections are 64 entries a row, a mask allows a third of the tokens, probabilities are
the five best. Microseconds from launch to the end of the stream, median of 40 picks, for
1 / 4 / 16 rows. Each figure is the median of three or six runs; the card was shared with other
work (load average 4 to 10), and the run furthest from the median was up to 35 % away.

| Row asks for | RTX 4070 Vulkan | RTX 4070 CUDA | RTX 3060 Vulkan | RTX 3060 CUDA |
| --- | --- | --- | --- | --- |
| most probable token | 32 / 49 / 128 | 23 / 29 / 57 | 80 / 110 / 240 | 42 / 77 / 119 |
| top-k 20, top-p 0.95 | 139 / 196 / 535 | 98 / 127 / 228 | 240 / 459 / 1154 | 137 / 243 / 602 |
| top-p 0.95 | 93 / 138 / 394 | 72 / 107 / 251 | 184 / 316 / 842 | 107 / 201 / 543 |
| most probable token, penalties | 36 / 50 / 111 | 27 / 32 / 57 | 70 / 108 / 223 | 37 / 63 / 110 |
| most probable token, a mask | 37 / 56 / 150 | 30 / 39 / 75 | 87 / 127 / 318 | 48 / 90 / 186 |
| top-k, top-p, penalties and a mask | 145 / 200 / 498 | 105 / 137 / 258 | 209 / 420 / 1165 | 141 / 269 / 676 |
| most probable token, probabilities | 95 / 171 / 520 | 60 / 92 / 209 | 178 / 366 / 978 | 97 / 183 / 451 |
| top-k, top-p, probabilities after the chain | 180 / 262 / 692 | 123 / 160 / 292 | 286 / 554 / 1505 | 160 / 320 / 745 |
| top-n-sigma, typical, top-k, top-p | 228 / 342 / 865 | 175 / 239 / 484 | 346 / 692 / 1894 | 227 / 478 / 1178 |

Device time of the parts of a CUDA pick, 16 rows (`sampler_steps`, an example of `ares-cuda`
that records an event after every part, one run):

| Part | RTX 4070 | RTX 3060 |
| --- | --- | --- |
| the best eight logits | 35 to 41 | 78 to 81 |
| the best twenty of the model's own logits | 44 | 101 |
| the best twenty of the set after the chain | 34 | 74 |
| the six levels of top-k 20 with top-p 0.95 | 130 | 388 |
| the three levels of top-p 0.95 alone | 124 | 306 |
| deciding six levels | 42 | 72 |
| the draw after the cuts | 16 | 55 |
| the pass of the probabilities after the chain | 17 | 59 |
| the pass that weighs every token | 90 | 212 |
| a mask | 22 | 74 |

A level with few tokens takes 19 to 25 µs on the RTX 4070 and 63 to 71 on the RTX 3060; the first
level of top-p alone, where every token has a weight, 69 and 140. Deciding a level takes 6 to 8 µs
on the RTX 4070 and 9 to 24 on the RTX 3060. Reading the 16 rows alone, one maximum per chunk,
takes 14 µs (51).

**In a decode step** (the 27B with its MTP block and the draft vocabulary on both cards,
`qwen35_run --engine 8 --generate 300 --sample`, seven prompts, windows up to 16 rows, a row's
logits split between the cards): the sampler's part of a greedy step is 0.036 ms on the RTX 4070
and 0.47 ms on the RTX 3060; a chain link, which ends in a pick over the draft vocabulary, 1.48 ms.
A step takes 31 to 41 ms by the number of links it drafts. With top-k 20 and top-p 0.95 the
sampler's part is 0.53 to 0.82 ms on the RTX 4070 and 0.95 to 1.25 ms on the RTX 3060. Most of it
is not the kernels (0.23 ms for 16 rows of the whole vocabulary on one card): between the parts of
a pick the two cards add up their partial results, 8192 values a row for every level of a descent.
What that exchange costs was not taken apart.

</details>
