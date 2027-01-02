# Speculation

The engine has every kind of drafter that llama.cpp and the owner's llama.cpp fork have, with
the fork's selection on top. Drafting is not a setting: it is how the engine generates.

| Part | What it is | State |
| --- | --- | --- |
| N-gram drafter (`ngram`) | continues the longest earlier occurrence of the current text, in this request or another: one suffix automaton over a corpus all sequences share (`NgramCorpus`, `NgramDrafter`; after TensorRT-LLM, SGLang and vLLM's suffix decoding), with a confidence per proposed token and a bound on memory. llama.cpp's map and cache variants are not built | built; takes part next to a model drafter, never alone |
| MTP (`mtp`) | the model's own draft block: one more layer of its own kind | built for every model on one driver (`blocks/mtp.rs`) in every placement, from the model file or a file of the block. The chain and its picks stay on the device. A chain has up to the window's rows less one links (7 on the 27B, 3 on the mixtures by default) |
| DFlash2 (`dflash`) | a small draft model that reads the target's hidden states at a few layers and proposes a block of tokens at once | built for the 27B and the mixtures on CUDA and Vulkan, in every placement. The pass keeps the lattice; the best-first tree is filled from it on the device (`ares_dflash_tree`) for every window and checked against the CPU reference (`dflash::Lattice::tree`) in tests. The kernels are `crates/cuda/kernels/dflash.cu` and `crates/vulkan/shaders/dflash_*.comp`. The chain walk stays for the chain paths. DSpark and DFlash 1 files are refused by name |
| Drafter selection | per step, for all sequences together: whose drafts go into each window, by expected tokens per millisecond of the whole step, from the step's price and the acceptance measured per drafter, position and sequence. A proposal that was not taken learns from what turned out right | `ares_sched::choose` |
| Adaptive draft length | the length that maximises the same number; a chain also ends as it is made where one more link would not raise it ([below](#the-chain-is-cut-by-the-drafters-own-probability)) | built, in the same call |
| Draft trees | several branches verified in one window, one row per node | built for every drafter (#21): the choice ranks tree offers by path chance, one row per node (`Offer::parents` in `crates/sched/src/window.rs`); DFlash grows a best-first lattice tree on the device (`ares_dflash_tree`; the CPU `dflash::grow_tree` is the reference it is checked against), the MTP block builds a tree from its links' candidate picks (`dflash::mtp_tree`, `blocks/mtp.rs`), and the n-gram drafter branches over suffix-automaton transitions best first by its acceptance table (`sched/src/ngram.rs`). Each tree is one record segment: row 0 is the newest token and rows 1.. are the selected nodes best first, with a per-row parent table and a depth-first traversal step word (`conductor::tree`). Shared blocks verify all nodes in one pass (attention ranges along ancestors, recurrent branch states saved in a device scratch slot, DFS traversal, n-gram and indexer ancestor reads); the accepted path commits its K/V rows at canonical cells and its recurrent/ngram/indexer inputs, MTP follow and DFlash taps by the path's source rows (`Commit::path`). Both the tree and the chain of the same pass compete as offers, in the same path-chance currency; the drafted nodes' first MoE layers' experts are read ahead from the store's online token route memory. Muse Glimmer verifies chains only (`Shape::draft_trees`, false with a sliding window): the rows of a tree would read their sliding window over the cells of other rows, and a ring of a sliding layer has no commit for the cells of an accepted path, so its drafters offer chains and its plan keeps no tree memory |
| Verification | windows of any length for any number of sequences in one step, then commit | built |

Every drafter produces the same thing: a list of proposed tokens, each with a chance of being
accepted. So selection and verification do not depend on where a draft comes from.

- An n-gram draft is written into the step record by the host.
- A model drafter's draft stays on the device, in a table the verify window reads (as SGLang
  does), and reaches the host with the picks. Carrying it through the host would copy it out and
  back between two kernels of the same device every step.
- A draft is cut at the first token the request's rule refuses, before it is verified (as vLLM
  does; [Structured output](structured-output.md#drafts)).

## The policy

Four decisions. None of them is a flag or a constant of one machine.

### Drafting is always on

The operator may choose which model drafters take part (`--drafters`) and the room for windows
(`--window`). The n-gram drafter costs nothing to ask and takes part whenever at least one model
drafter does, never alone: a server without a model drafter (`--drafters none`, a file without a
block) does not speculate, and the plan says so.

`--drafters` names drafters by kind (`mtp`, `dflash`) or by file. A kind the model file does not
carry is fetched, and every drafter is written in Q4 and Q2 at its first load and kept by the drafts
that are right ([Models by name](models-by-name.md#the-drafters)).

**Where the block drafts.** Alone or under a tensor split: on the device that embeds. Under a
layer split: on the last device, which holds the head, for every model (Flash-Next with its own
MTP file on an RTX 3060 and an RTX 4070 without peer access accepted 0.56 to 0.62 of the drafts,
[two-small-cards.md](../experiments/two-small-cards.md)). Both models' DFlash drafters go there
too ([below](#under-a-layer-split)).

### What drafts by default

Without `--drafters` the first load with a setup measures it (#492): the model with its MTP block,
with its DFlash drafter, with both and with none, as far as it has them. How the load goes through
them, in what time, and what is kept is in
[Models by name](models-by-name.md#chosen-by-measurement). It is measured because it depends on the
machine: a drafter takes VRAM the expert tiers or the context would have, its windows read experts
that may be in no tier, and two drafters together draft better than one only where their passes cost
less than what the second gets right. The load compares drafters greedily, while a request that
names nothing samples as the file says.

One lineup pays against a cheaper one (`acceptance::Speed::against`) when its answers are surely
faster and its prompts and short answers are not surely slower, or slower by at most 5 % (the mean)
where the answers gain at least four times as much (`COST` and `GAIN_PER_COST` in
`load/acceptance.rs`, the one place of the rule). The log gives the verdict with its numbers.

- A dense model file the table does not know that carries a block drafts with it, not measured: the
  block takes little VRAM, and it is asked only where that pays.
- A file whose block is older than the table's (`older_by_default`) does not draft with it.
- What `--drafters` names drafts without the comparison.
- A mixture with `--split layer` compares its MTP block with none only; its DFlash drafter drafts
  there only when `--drafters` names it. So does one whose first load found a range of layers on each
  card the fastest way ([server.md](server.md)): it is loaded as with that option. Cards that are split
  by layers otherwise (several on Vulkan, more than two on CUDA) compare all lineups, as one card does.

Qwen4-35B-A3B's block on two 12 GiB cards makes answers 45 % faster and prompts 2 to 3 % slower,
so it drafts ([qwen4-35b.md](../experiments/qwen4-35b.md)). The lineups of the 27B, Flash-Next and
Muse Glimmer are in [the measurement](../experiments/speculation.md#what-drafts-by-default-chosen-at-the-first-load-measured-2026-12-23-492).

### The price of a step is a table

The price is by rows, because the weight kernels read their rows in launches of eight and a ninth
row is a second launch (25.4 ms of weights for 8 rows of the 27B, 31.0 for 16).
`Conductor::warm_up` measures it on the devices at load:

- steps of every row count a window can have, shaped as steps are (windows of several rows that
  keep their inputs, prompt rows that are certain);
- then the doublings up to a piece of prompt;
- and windows whose draft rows the block fills, from 2 rows to the longest window, for the time of
  its chain by length.

The longest step runs first, so that the cards are at their full rate for the short ones (and once
more where its rows then cost more than those of the next size, which would keep prompts from it). The short
steps (`short` in `conductor/measure.rs`) run in passes over all of them until the two fastest times
of each agree within 5 %, five passes at most, and those of up to 24 rows at least twice; the long
ones run once. Two runs in a row were not
enough where the driver had to compile the kernels: a driver may first give a kernel slow code and
improve it, and windows of 4 to 8 rows were then priced twice too high
([`vulkan-pauses.md`](../experiments/vulkan-pauses.md#the-price-of-a-step)).

The steps that run keep the table true ([below](#prices-that-stay-true)).

**Rounds and steps for prompts have a table each** (`ares_sched::PriceTable`,
`Conductor::prices` and `prompt_prices`). Both start from the load's measurement, and each step
corrects its own. The drafts are chosen from the rounds' table. The size of a prompt's step, the
share and what computing a page of the prompt cache again costs come from the prompts'. A table has a term for the cells its rows read, and a cell costs a round
about fifteen times what it costs a prompt's step, whose hundreds of rows read it together (27B on
the two cards: 0.20 ms against 0.013 for 1,000 cells). One term over both followed whichever ran
last, and had prompts read in steps too small.

**The cells of a round are those its rows really read** (`Load::window`):

- the rows of a chain read the cells before the window together, once, whatever the chain's length;
- every row of a tree reads them again, since the rows see different ancestors
  (`Planner::tree_row`). A tree of eight rows costs the 27B about 45 ms more than a chain of eight
  at 32K cells and 1 ms more at 1K, so trees are chosen at the start of a context and chains deep
  in one;
- where a row selects its cells (`Model::attention_span`), every row counts its own span.

**What a cell costs is what steps take beyond the load's price of their rows**, over the cells they
read: one number, a line through zero (`ExcessFit`). Every step that reads cells tells it, also
where all have the same rows at the same depth (one request that decodes). A step counts by the
square of its cells, and hardly while it reads fewer than about 1,000 cells for each of its rows,
where a busy machine's milliseconds would be read as dear cells. A chain reads its cells once for
all of its rows, so one of eight rows counts by half at 8K cells, where a tree does at 1K. That is
on purpose: a round takes a millisecond or more beyond the load's price whatever it reads. Replayed
over two traces of the 27B with the term learnt from chains alone, trees between 8K and 16K cells
were priced 3.2 and 5.9 ms above what they took, and 3.9 and 8.8 ms with the damping by how often
the cells are read.

The rows that ride along in a prompt's step count their cells with the prompt's, at the same price,
although each reads them alone. With replies much deeper than the prompts (100K cells against 8K)
the term comes out too high, and the next deep prompt can start in smaller steps until its own
steps have corrected it. Taking the riders' cells out at the rounds' price changed nothing in six
traces of agents up to 30K cells deep (the steps off by 9 to 14 ms on average, both ways).

A model whose steps wait for what they fetch
takes longer than at load for other reasons, so its term is fitted together with base and rows over
the steps that ran (`ContextFit`). The prompts' table of such a model has no term for cells
(`PriceTable::for_prompts`): it sees few steps, and a fit over the first few reads what one waited
for as the cost of its cells. Replayed over five traces of the 35B, a fit of its own had a tenth of
one trace's plans halved; without the term none was, and the steps were priced as well as by the
one table of before (off by half of a step's time on average, both: what they wait for decides).

### Acceptance is measured per drafter, position and sequence

`ares_sched::Acceptance`. Position `i` is accepted *given* that the positions before it were, so a
draft that failed at position 2 says nothing about position 3.

- A new sequence starts from what the engine has seen of that drafter at that position, and from a
  prior of 0.6 before it has seen any.
- The sequence's own counts, which forget gradually, outweigh the start as they come.
- The n-gram drafter's chances are its confidence per token (match length and how earlier
  occurrences went on), which verification corrects.

### The choice is one number

Tokens per millisecond of the whole step:

1. Every draft row is worth the chance that it and the rows before it are accepted.
2. Rows are ranked by that chance across all windows of the step, and the step takes the first `m`
   of them, for the `m` at which the rate is highest. The price has edges, so every `m` is tried.
3. A drafter on the devices pays its chain once for all windows that use it, however long the
   longest is.
4. Which drafter a sequence uses is tried one sequence at a time and kept when the step's rate
   rises; lengths are then tried one shorter and one longer.

In 300 random cases of two sequences, two drafters and chains of up to five rows this is the best
of all choices in 293 and never below 97.9 % of it.

## Prices that stay true

A price measured once goes stale, and a price that is too high keeps its own size from running, so
nothing would correct it. Flash-Next's first table, measured before its tiers held any expert, kept
every window from being chosen; on the 27B one late step under CPU load moved a row count's price
a fifth of the way to a value ten to a hundred times too high. The table (`ares_sched::Curve`, for
the rows of a step and for the links of a chain) therefore follows two rules.

**The price of a size is the mean of its last eight measurements without the largest** (the
smallest of up to three):

- Other work on the machine only adds to a step, so one late step in eight moves nothing.
- It is a mean, not a median, because part of a step's time is its own and comes unevenly: a step
  of Flash-Next that misses experts takes several times as long, the more often the more rows it
  has, and a size delivers its tokens over its mean time. (A median-like price made the server
  choose windows whose usual step was cheap and whose mean was not.)
- A size that changed is followed as its measurements are replaced, wholly after eight. The fit of
  the context term takes no step that took more than twice its price.
- A model whose steps wait for what they fetch (`Model::steps_wait_for_fetches`: every mixture,
  whose experts in no VRAM tier are brought while the step waits) is priced by the plain mean of the
  eight (`ares_sched::Estimate::Mean`): its dearest step is not late, it is the one that fetched,
  and what a size fetches is what it costs.
- The first round of such a model behind a step that read a prompt teaches no price. The prompt's step took the slots
  of experts the round needs, so it waits for them however few rows it has: on the 35B 27 ms more behind a prompt of
  1000 to 4000 rows and 80 ms more behind a longer one, where the second round behind it has hardly any or
  14 ms. One such step of 215 ms had a row believed 38 to 44 ms, not 13, for a whole reply
  ([qwen4-35b.md](../experiments/qwen4-35b.md#drafts-with-several-requests-at-once-2026-12-31)).

**A size that has not run for 256 measurements of the table is old:**

- Its price is held between the prices of the nearest current sizes on either side (fewer rows do
  not cost more, more rows do not cost less).
- A window is chosen at the price to *try* it at (`Curve::trial_ms`): that of the nearest smaller
  current size, as if its extra rows were free. So it is taken whenever its rows could pay at all.
- The step measures it, and the measurement stands beside the old price; the smaller of the two is
  the price. It is tried a second time, so one late step among the two does not waste the turn.

No size can be locked out. One late step moves nothing. A price too high for any other reason (two
late steps, a cold start, a busy stretch, a text that missed its experts) is old after 256 steps
without the size and is replaced by one step at the trial price. A size not taken even at the
trial price cannot pay at any price. Trying costs at most two steps per size in 256, and their rows
still verify drafts. The prompt's share of the time (`Share`) reads the plain prices, so a trial
price never shortens a prompt's turn.

The size of a prompt's step follows the same rule (`Conductor::piece_rows`): it is cut, to the next
whole number of the model's tiles or to half (`Model::piece_multiple`), while its price is above `RuntimeConfig::piece_ms`, and once the price of the size above the one that fits is
old (256 steps for prompts without it), that size is taken where it fits at the trial price. Only
the next size, so that a trial takes at most about twice the time of a step that fits and not many times
(`a_size_of_a_prompts_steps_that_was_given_up_is_tried_again_and_taken_back`).

**The measurement at load stays.** It gives every size a price before the first request, all taken
under the same conditions, which fixes the table's shape (where a launch ends), and its first steps
pay the first use of every kernel. A price rises with the rows: a size that measured more than a
larger size waited for something that was not its work (an expert from the drive that the larger
step then found in a tier), and is held to the larger one's price. The log says which sizes were
held and what they measured (`Calibration::held`,
`a_size_that_measures_more_than_a_larger_one_is_priced_as_that_one`).

**A mixture measures after its tiers are filled** (#70). Measured before the fill, every step of a
few rows waited for the drive (one row 22.9 ms, two 118.7, three 166.4, eight 80.9 on the two local
cards), which priced every window out.

- The warm-up runs only the first steps (`RuntimeConfig::warm_up_prices`). `Runtime::measure_prices`
  runs the measurement once the fill from the usage profile is done, on pages of the pool nobody
  holds (`the_steps_that_measure_the_prices_leave_what_the_cache_holds`), while the experts' heat
  learns nothing from its steps (`Model::measuring`).
- The fill is a request. If its last step verified drafts, its windows are left for the next record
  to commit, and the measurement's first step commits them (#231).
- A price that is too high on a cold device still comes down as above
  (`windows_priced_out_on_a_cold_start_are_tried_again_and_chosen_when_they_pay`,
  `windows_priced_out_on_a_cold_start_are_tried_at_once_when_the_prices_are_aged`;
  `Runtime::age_prices` makes every price old at once).

## The chain is cut by the drafter's own probability

The acceptance per position is an average: it says the third draft is right six times in ten, not
whether this one is. The drafter knows more. The probability it gave a draft
(`SamplePick::confidence`: the pick's share among the row's eight best logits, which the sampler
reports for every row) is counted against what verification found (`ares_sched::Confidence`,
sixteen ranges of probability, starting from the probability itself and moving to what was
observed). That gives the chance of a draft the drafter has just made.

A chain is made link by link, so the rule applies where it is made. One more link is made when it
raises the step's rate, the number windows are chosen by:

`mean of max(0, reach * chance - rate * row) >= rate * link`

| Term | Meaning |
| --- | --- |
| `reach` | the product of the chances of the drafts made so far |
| `mean`, `chance` | over the drafts of late, by the probability the drafter gave them: that of the next is not known yet. How often a draft is how sure is counted over all drafts made, with one decay (about the last 1000), how often it is then right over those verified |
| `rate` | the tokens per millisecond the step was chosen for |
| `row` | what the row of the next draft costs the verifying step, with the cells it reads, by the table of prices: the cheapest average over it and the rows that can follow it in the window. Once the link is made its chance is known, and only a draft worth its row is verified |
| `link` | what the curve says the link takes, divided by the chains of the step that go on to it, which make it together: this one, and of the others as many as got over the bar of the round before |

Where a row costs nothing this is `reach * mean >= rate * link`, the rule until 2026-12-30. A model whose
rows miss experts pays for each.

**The bar of a sequence.** The bar and the worth of a probability are those of all texts together, but a
draft the drafter gives 0.6 is right more often in a call of a tool, which it knows by heart, than in prose.
So the bars a window gets are divided by how many times as often as the drafter's its own drafts were
accepted, once for each draft up to the link's (`Drafting::bars_for`): a sequence the drafter fares well with
goes on at a lower reach, one it fares badly with ends sooner. With one bar for all the 27B wrote its calls of
tools 8 % slower than before there was a price of the row. A new sequence has everybody's bars.

**Why an average, and why shared.** A step can cost 15 ms more from one row on, where a launch of the
weights ends, and the rows behind it next to nothing. Four sequences reach such an edge, and a bar that
charged it to the one row at it, and the whole link to every chain, ended chains that paid: the 27B on two cards
wrote 9 % slower with four agents (2026-12-30, before a merge). The two forms were chosen in a simulation of the
policy with one to eight sequences on the prices of three models.

The rows of a drafter that makes all of its drafts in one pass (DFlash2) are no price of a link: it ends
no chain, and the choice of its window pays for its rows.

**The first link** is asked for by the same rule (`Drafting::ask_for_first_link`). The windows are
chosen at a drafter's average, as if each of its drafts were verified. On a model whose rows are dear that
is near break-even for a drafter that is right half of the time: after a text it guessed badly it was
no longer asked, so it showed nothing better, and Mistral 5 Nano's block could hardly draft for more than a
thousand tokens. But a chain asked for costs its link, and only a sure draft its row. So where no window
pays, the chain is made all the same if its first link's bar is under 1, and the round then
verifies what it is sure of. The bar speaks for all sequences together. One whose own first drafts were not
right often enough to pay for a row is not asked: a text the drafter is sure of and wrong about costs
that text its drafts, and no other. And only a sequence that drafts by itself is asked for so: beside
others a round is shared, and what it takes longer a prompt that waits has less.

The conductor writes the table of chances and, for every draft row, the reach its link needs
(`ares_sched::Confidence::need`) into the step record ("draft bars"). The drafter multiplies the chances of its
picks and ends the chain at the first link whose bar the reach misses. There is no threshold of its
own: where neither the link nor its row costs anything it is always made, and one that costs more than a
token never.

A link not made comes back as no draft (`u32::MAX`). The choice of a window's drafter knows it: a
chain is priced by the links expected to be made (the share of drafts that leave a chain above each
bar), and a draft row counts only as often as its link is made behind a right draft.

Once a drafter has said what its drafts are worth, its chains are asked for as many links as the
step has rows left for (`Conductor::want`): the bars end them, and rows that are not verified cost
nothing. The acceptance per position chooses the drafter and sets the rate, never the length of
such a chain. It did once, and a server could draft poorly for as long as it ran (#500): a position
no chain gets to is never tested, so two unlucky first tries of the third link kept every chain at
two.

## The chain runs in a step of its own

A round in which sequences take model drafts is two records (`Conductor::chains_first`).

1. **The step that only drafts** (a flag of the record). Its segments are the windows whose drafts
   the model makes, as long as their chains are asked, with the sampler rows their links pick with
   and the draft bars. The model makes the chains and nothing else; nothing is left to commit. What
   else the record carries (the previous step's commit, copies, page tables, freed pages) is
   carried out as in any record. The drafts come back with what the drafter said of each.
2. **The round.** Now the conductor knows every draft and chooses how many of each chain or tree
   to verify by the same rate (`Drafting::shorten` over `ares_sched::choose`, the chain already
   paid for): a draft is worth its probability's chance (`ares_sched::Confidence`) times the
   chances of the drafts before it. A model drafter that made a tree offers both the tree and its
   greedy chain to the scheduler; when the tree holds the chain's tokens, the chain is priced by
   the tree's path chances along that path, so the two shapes are compared in one currency (one
   row per node); a token the tree does not hold falls back to the drafter's calibrated
   probability. The n-gram drafter offers its tree and chain the same way. A draft the request's
   rule forbids is cut with the ones after it. Drafts not taken leave no rows and their cells
   leave the table.

The round verifies the rest as tokens, with the masks and corrections their paths give, like n-gram
drafts. So a request with a rule takes the model's drafts through the token that makes the rule
bind and is masked from there (`tests/free_drafts.rs`), and a request with penalties takes them
too, each row corrected for its path.

- The record also carries each draft row's worth: the chance that the drafts up to it are right
  times what a token costs at the round's rate. A model whose rows may wait for the file uses it to
  decide whether a row is worth the wait ([Weights](weights.md)).
- A row the model leaves (`StepOutput::inexact`) gives no draft from it on: the conductor accepts
  at most the drafts the rows before it tested.
- The price of a chain is what the step that only drafts took, round trip included; the price of
  the round's rows is the round's.

**One place decides.** The conductor with `ares_sched::Drafting` keeps what the engine knows of the
model's drafters (acceptance and confidence, chain prices, link bars, the worth of a token) and
chooses a round's windows. A model only makes chains and runs the step it is given. A tree of
drafts would extend the same choice: its rows ranked by the chances along their path.

**The MTP driver in the step that only drafts** enqueues its chain on the device and copies every
link's picks to the host. Where a bar can end the chain (the least chance in the table would not
carry the reach over it) the device thread waits for those picks before it enqueues the next link;
where no pick could end it, nothing is waited for.

## Why `--window` is the one option

The one real limit on a chain is the room the model reserves per row of a window: the inputs kept
for the commit (3.6 MB), the logits (1 MB), a chain link's scratch and the carry of the hidden
states, about 5 MiB a row for the 27B, for every sequence. So that is the one option, `--window`.

Its default on the 27B is the rows of one launch of the few-row weight kernels
(`ares_cuda::MAX_BATCH`, 8): inside a launch a longer window costs rows but no weights, and the
table measured at load says what a second launch costs, so a longer window is only worth reserving
for text that is copied for many tokens in a row. On the mixtures it is 4 (at most 8), where a
rejected draft costs what a token costs: 8 is faster for one request behind a long prompt and slower for
two at once ([qwen4-35b.md](../experiments/qwen4-35b.md#drafts-with-several-requests-at-once-2026-12-31)). Everything below the window is the policy's: a window of 8
rows is a possible chain of 7 links, and a step uses as many as pay.

A step's cost is not a line (`base + per_row * rows`): the ninth row costs a launch, which the
table sees.

## The n-gram drafter

An automaton, not a trie of runs: the longest match of a sequence's end is not searched for at all,
it is where the suffix links of the sequence's own state lead. An insertion is constant work: a
token costs two states and three transitions whatever the match length, where a trie of runs up to
`d` tokens costs `d` nodes and `d` lookups per token and never matches more than `d`.

- An automaton cannot forget, so the corpus is two of them: when the young one is full the old one
  is dropped and the young one becomes the old. Text is found for one to two automata's worth of
  tokens (64 MiB hold 260 000 to 520 000).
- Each state keeps where its most recent occurrence went on and how many of its occurrences went
  on.
- A proposed token's confidence is read from a table by the matched context's length and how
  earlier occurrences went on (once; always this way; mostly; seldom). The table starts from
  measured acceptance and follows what verification reports.

## The MTP driver

`blocks/mtp.rs`, one for every model. A model gives it its MTP layer (`MtpLayer`: the launch plan of
a link and of rows that only write keys and values; the lag between a pair and the block's cell; the
per-sequence state links change) and the rows where its hidden state is tapped (the 27B: the final
hidden state, `output_norm` of the residual after the last block, in the step's `xn`; the mixtures:
the residual streams after the last layer, or for a block on a plain residual, Mistral 5 Nano's, the state
its head reads ([`recurrent-kinds.md`](recurrent-kinds.md#the-draft-block))). Everything else is the driver's.

- **Pairs and cells.** The block reads a token and the model's hidden state of the position before
  it. The pair of the token at position `p` is the block's cell `p - lag` (the 27B 0, the mixtures
  1). The **carry** of a slot is the hidden state of the sequence's last row that counts, with a row
  of zeros behind the slots for a sequence's first pair.
- **Following the model.** At the start of a step, before its prefix-cache copies and before any
  tile is converted, the rows of the model's last step that count (all rows of a prompt slice or a
  single row, a window's accepted rows, which the record tells) give the block their pairs behind
  the first: rows that only write keys and values. The hidden state of the last row that counts
  becomes the carry; a replay's cells are cached, so it moves only the carry. Rejected rows are
  never followed, so nothing the block writes is undone and a layer with state per sequence
  (Flash-Next's indexer) needs nothing else.
- **Launch size.** A mixture's block follows in launches of an eighth of the parts' own step rows
  (64 beside steps of 512), on the many-row kernels, with a scratch that holds only what writing
  keys needs (`Options::whole_rows`: queries, attention output and experts are sized for a link's
  eight rows). Its buffers grow with the parts' own rows (59.7 MiB on the 35B at 512, 164 MiB at
  4096; [qwen4-35b.md](../experiments/qwen4-35b.md)). Launches of eight rows took 509 ms for a
  prompt of 9 637 tokens on the RTX 4070, against 82 ms in launches of 64.
- **The newest cell** of every sequence of a step that does not draft only writes keys and values;
  for one that drafts it is link 0 of its chain.
- **Launches that only write keys** (following and the newest cells) are decided one at a time, each
  when the ones before it are enqueued (`Driver::key_launch`). A launch of a mixture's block prepares
  its K/V group like a step (tiles its rows write get exact slots, tiles its sequences left are
  converted), so whether a row's tile is held converted, and the row a replay that writes nothing,
  is only known then. A row behind a row of its sequence that writes in the same launch writes too,
  and a sequence's writing rows behind non-writing ones begin a launch of their own, so every
  segment is a replay as a whole: the K/V group prepares a segment by its first row. (Deciding all
  rows before the first launch made a prompt slice's unslotted tiles look converted, and a launch
  that crossed a tile wrote into a converted entry; the device reported status `0x4`.) The 27B's
  block prepares its group once per model step, before it follows.
- **The chain.** Longest chains first, so a link's rows are the first rows of the link before. The
  records of every link (record, sampler settings, where each pick goes, the layer's plan) are
  uploaded with one copy. Link `j` pairs the pick of link `j - 1` with the block's own output of that
  link. Each pick is made by the device sampler from the draft head (the head view's first rows of
  the output head) with the settings and noise of the row that will verify it, and written into the
  step record's token array, the next link's record (whose embedding rows the device keeps) and the
  step's list of drafts. The host reads the picks at the end of the step, and before a link only
  where a bar may end the chain.
- **Provisional cells.** The cells of links after the first are provisional: the layer's
  per-sequence state is saved behind link 0 and restored behind the last, and their keys and values
  are written again when the model has passed them.
- **Forgotten links.** A bar can end a chain before links the driver laid out run, so what a layer
  keeps for the links of a step (the 27B's attention plans) is dropped when the next step's links
  are laid out (`MtpLayer::forget_links`); otherwise the next chain's first link would take such a
  plan and read past its tables (`qwen35_mtp_device.rs` cuts a chain and runs it again).

**Where the block lives.** On the device with the first rows of the output head: alone or under a
tensor split the device that embeds, under a layer split the last one, whose final hidden states it
follows. The embedding table on the host is shared by the parts that stage rows from it. Its weights
come from the model file (`--drafters mtp`) or a file of its own (`--drafters FILE`): `qwen35-mtp`
for the 27B (the block's tensors under the model file's names `blk.<n_layer>.*`, or unsloth's
`MTP/mtp-Qwen3.8-27B-*.gguf`, whose copies of embedding and head are left), `qwen4exp-mtp` or
`qwen4exp` for Qwen4's mixtures, `nemochonk` for Mistral 5 Nano.

**What a mixture's plan counts for it** (`BlockPlan`): its dense weights, its K and V in VRAM, its
indexer's keys of every page and its buffers, by the sizes its opening reserves, on the device with the
head; and its share of a page, so that the context and the near pages are weighed with it. A test holds
the plan to what the block took (`nemochonk_mtp.rs`). Until 2026-12-29 it was the weights and 128 MiB,
which is less than the keys of Mistral 5 Nano's block alone at a million tokens (256 MiB). The outlook of
a model that is not there yet still takes the 128 MiB (`drafter_bytes`). A mixture refuses a block that
its plan does not count (`Mixture::with_mtp`).

**The block's K and V are `q4`**, the only format it has: drafts are accepted at the same rate as
with `q8`, and it takes 1.1 MiB per 1000 tokens where `q8` took 2.1. Its head is rows of the output
head and takes nothing of its own.

<details><summary>Measured on the 27B (2026-11-10)</summary>

Tensor split 0.625 / 0.375 over the RTX 4070 and RTX 3060, at most three drafts, the fork's draft
vocabulary of 66 343 tokens, 300 tokens per request through the chat template: 79, 76 and 79
tokens/s for German prose, English prose and code greedy, 76, 72 and 83 sampled (temperature 1,
top-k 20, top-p 0.95), against 40.5 without drafts and 62 to 67 for the fork with its production
flags. A chain link costs 1.46 ms (it reads 335 MiB of the block and 278 MiB of the head); a step
34 ms for 2.5 to 2.9 tokens; the first draft is accepted in 74 to 83 % of the steps. The block takes
335 MiB of weights.

The block's K and V in `q8` against `q4`, 11 000 drafts each: first draft of a window 67.4 % against
67.1 %, second 64.7 % against 65.8 % greedy; 70.3 % against 70.3 % and 64.5 % against 66.6 %
sampled (`z` below 1.3); 74.5 / 76.1 against 74.8 / 76.8 tokens per second. On the `Q4_K_S` file
over both cards, 3000 drafts each: first draft 69.9 % against 67.8 % greedy, 63.2 % against 64.9 %
sampled.

</details>

## The text with drafts is the text without

Token for token, with the fast kernels as with exact products, greedy and sampled with the same
seed. A step verifies a window of rows of a sequence, and row `k` gives the logits that a step of
that row alone gives after the `k` rows before it were committed, bit for bit:

- the weight kernels give a row the same product in any launch of a decode step;
- the recurrent blocks carry their state from row to row as single steps store it;
- attention plans every generated row as if it were the only row of its step ([Devices](devices.md)).
  A node of a draft tree is the row alone at its depth: it reads the cells before the window and
  its ancestors' cells (`kv::tree_row_cells`), and the planner cuts them into the pieces it cuts
  the cells of a chain row at that position into (`Planner::tree_pieces`), with the tile a step
  of its own would read converted. Which shape a step verifies, a tree, a chain or no drafts, is
  chosen by measured prices and the acceptance a server has learnt so far, so it differs between
  one request and the next; the reply cannot. Until 2026-12-21 the planner cut the rows of a
  branch by the ranges they read, and the same greedy request gave other tokens asked plain and
  streamed on the 27B (#457).

| Test | What |
| --- | --- |
| `crates/model/tests/qwen35_windows.rs` | every kind of block, every K/V format, windows with rejected drafts, made-up models: every logit, the recurrent state, the stored K and V |
| `a_row_of_a_draft_window_picks_what_it_picks_alone_on_every_placement` in `tests/qwen35_device_runtime.rs` | the synthetic served model on one card, in a tensor split and in a layer split, every format |
| `a_row_of_a_window_has_the_bits_it_has_alone` in `ares-cuda` | the kernels and the plan |
| `tests/gpu/real_drafts.rs` in `ares-server` | the 27B over HTTP, by the hash of a reply's tokens |

<details><summary>Why attention plans every row as alone</summary>

When a window's rows were planned as one item, replies with drafts parted from replies without:
with K and V in `q8`, 6 of 6 replies of the `IQ2_XXS` file on the RTX 4070 parted (after 213 to 845
of 1100 to 1500 characters) and 4 of 6 of the `Q4_K_S` file over both cards; with `f16` none did
(`qwen35_run --engine 8 --undrafted`, German prose, English prose and code).

A probe ran a step's blocks one by one (`Harness::blocks`) and fed every block of a window the rows
the single rows had fed it (Qwen3.5-0.8B, windows of 4 and 8 rows after 200 to 700 tokens). Every
recurrent block, with its feed-forward half, norms and products, gave a window's row the bits of the
row alone and left the same state after the commit. Every attention block gave other bits (off by up
to 7e-3 of its largest output) while the stored K and V were the same bytes. With `f16` every row was
equal, and with `q4` as long as every tile was still exact. What depended on the step was the read:

- **The kernel.** One row over quantized K and V in converted entries ran on the direct kernel
  (15-bit queries, integer products), a window on the tensor cores (f16 operands). They differ by
  about 1e-3.
- **The pieces.** A row's cells are cut into pieces whose states are merged in rounded sums. The cut
  followed the last row of the window and every other row of the step, so a window that began a new
  table entry cut its earlier rows differently than a step of their own would.
- **When a tile is converted** (`q7` to `q4`). A step converted the tiles that had left the newest
  cells as of its first row, so a later row of the window read a tile exact that it reads converted
  in a step of its own.

Rows of different sequences in one step were always equal to the rows alone (each is its own item
on the direct kernel), and the difference did not grow with the context.

</details>

## Drafters as kinds

A drafter is a kind the runtime knows, not a feature of one model. Each kind has one name
everywhere (types, modules, files, options, statistics, logs): `ngram`, `mtp`, `dflash`.

- The n-gram drafter is the runtime's own and has id 0 (`ares_sched::NgramCorpus`,
  `NgramDrafter`).
- A model lists the drafters it runs on its devices, its model drafters (`Model::drafters`: a kind
  and the most drafts it makes per sequence and step). The record names them by their place in that
  list plus one. Their drafts are the model drafts (`DeviceModel::model_drafts`).

| Kind | What | Cost of one more draft |
| --- | --- | --- |
| `mtp` (`DrafterKind::Mtp`) | the MTP block, from the model file or a file of its own; a chain of links on the MTP driver, ended by the draft bars | a link's device time |
| `dflash` (`DrafterKind::Dflash`) | a drafter model from a file of its own that reads taps of the model; one pass makes every draft of a window | none once the pass runs |

`--drafters` names them comma-separated, by kind or by file (taken as an MTP block or a DFlash
drafter by the architecture it names, refused otherwise). `--draft-vocab` is the head view of every
model drafter. `Runtime::measure_drafts` counts drafts that are right: every window carries so many
drafts of one drafter, whatever they cost, and no other drafter's.

A window whose drafts a model drafter makes has the model-drafts flag in its segment and the
drafter's id in word 6. The conductor keeps per drafter:

- a curve of what its drafts cost (measured at warm-up for 1 to the longest window, then by the
  steps that only draft);
- an acceptance per position, per sequence and of the engine;
- a confidence by the drafter's probability.

`want` offers every drafter's chances for every sequence; `ares_sched::choose` takes the drafter and
length that raise the round's rate most. One step that only drafts makes the drafts of every window
that takes a model drafter (a step in which two sequences took two drafters prices both curves with
the step's time). The device part keeps one list of drafts per step, written at each window's place
in segment order, whichever drafter made them. Statistics count drafts by source.

## The DFlash drafter

`ares_model::dflash` is the drafter for every model that has a DFlash2 file (after the fork's
`src/models/dflash.cpp` and `common/speculative.cpp`): five layers of the model's width, with no
embedding table and no head (those are the model's).

- For every computed token the model hands over its tap before the target layers (the *taps*):
  the residual stream (`layer_input`), or what the layer's first half reads, the mixed streams
  (`attn_input`). The drafter fuses them (`fc`, a norm) and stores every layer's key and value of
  the result at the token's position.
- A pass takes the block `[newest token, mask x 7]` at the next positions and runs it through its
  layers: RMS norm, a dynamic convolution of two taps over the block before and after attention and
  the feed-forward part, attention over the stored cells of the last 2048 positions and the block
  itself, SwiGLU.
- It normalises, multiplies by the model's draft head, keeps the 16 best tokens of rows 1 to 7, and
  scores each candidate after each candidate of the position before through the selector (a gate of
  256 values per row; rows of two tables of 256 values per token). A window takes no more drafts
  than it asks for, so these steps run only for the most drafts any window of the pass takes (see
  "Only the positions a window takes", below).
- The chain is the greedy walk through that lattice: at each position the best score after the pick
  before. Its probability is the pick's share of the softmax of that row, which the conductor reads
  like the MTP block's.

**The tap** comes from `dflash.target_feature_tap`: `layer_input` is the residual (the mean of the
hyper-connection streams of a mixture), `attn_input` what the layer's first half reads (the mixed
streams the read of the layer's first mixer leaves at `m`). Without the key the target decides:
Qwen4-35B-A3B (the mixture whose default context is 262 144 tokens) reads the attention input,
every other model the residual. The load line says which tap and whether the file or the model
chose it. A dense model has one stream, where the residual is not normed or mixed, and refuses
`attn_input` from a file by name. `tools/dflash-gguf.py` writes the key from
`dflash_config.feature_tap_mode` (`hc_mean` -> `layer_input`, `attn_mix` -> `attn_input`), and for
a 35B target defaults to `attn_input`, as llama.cpp's converter does.

**Attention inside the block** follows the file (`dflash.attention.causal`, SGLang's `is_causal`):
Inco AI's drafters let every row see every row of the block; RadixArk's drafter of Qwen4-35B-A3B is
causal (SGLang runs it as a decoder layer). The reference and the kernel (`ares_dflash_attend_part`)
take the flag; a row's window of the block is the first `r + 1` rows or all of them.

**Attention over the ring, split over its cells.** A block of one sequence, one K/V head and one
chunk of 256 ring cells is one thread block (`ares_dflash_attend_part`; the grid has one more chunk
for the block's own rows, in f32): the chunk's keys and values go through shared memory once, 32 cells
a tile, for every query that reads the head (the heads per K/V head times the rows of the block, at
most 64: 32 on the 27B, 64 on Muse Glimmer and the 35B), and each warp keeps an online softmax for
its queries. A chunk leaves the maximum score, the sum and the 128 weighted values of each query;
`ares_dflash_attend_merge` combines them in the order of the chunks, a warp per query, so the bits do
not depend on the launch. The kernel before it was a block per head and row walking the ring a cell at a
time, which read every K/V cell once per query head and filled 32 blocks of a 46-multiprocessor card.
The partials are scratch (`dflash_attend_scratch_bytes`: 132 floats per
query and chunk, 9 chunks). `the_split_attention_is_the_attention` (`crates/cuda/tests/dflash.rs`)
holds the pair to a host attention in f64 to 1e-5 (measured 1.1e-6) over a ring that has wrapped,
a window clipped by the sequence's first position and by the window's, blocks of 8 and 16 rows, 1, 2
and 4 query heads per K/V head, with and without the causal block.

**Files from SGLang.** A drafter published only for SGLang (`DFlash2DraftModel`, safetensors) is
converted by `tools/dflash-gguf.py`. Its target layers are written one higher than the config names
them: SGLang names the layer whose output is read (it captures before layer `i + 1`), Ares the layer
whose input is. The rest is renaming: SGLang's convolution keeps its fixed weights as
`[side, tap, channel]` and reshapes the projection to `(side, tap, group)`, the order the reference
and the kernel index. `tools/dflash-sglang-ref.py` writes SGLang's computation out in numpy from
the safetensors alone; `the_reference_computes_what_sglang_computes` in
`crates/model/tests/dflash.rs` runs Ares' reference on the converted file with the same inputs. On
RadixArk's drafter: hidden states 6.7e-6 apart, the same candidates in the same order, the same
drafts ([qwen4-35b.md](../experiments/qwen4-35b.md)).

**What is shared and what is the model's.** The loader reads the shape from the file (block size,
taps, selector, convolution, rotary base and sections, window, mask token) and refuses by name a
variant it does not run: DSpark (a Markov head, yarn rotary, drafts from the anchor), DFlash 1 (no
selector), LiLiCorr, the DeepSeek-V4 and Mistral Large 4 drafters, gated attention, a vocabulary or
head of its own, a norm per tap, a scale or a soft cap of the logits. Everything stateful is the
drafter's: the fusion, the ring, the pass, the selector, the walk, the list. A model gives four things:

| | The 27B (`dense/part/dflash.rs`) | The mixtures (`mixture/part/dflash.rs`) |
| --- | --- | --- |
| Tap | the residual `x` before each target block; under a tensor split every device holds it after the merge, the drafter's device reads its own | the tap `dflash.target_feature_tap` names: without it `layer_input` for Flash-Next (the mean of the four hyper-connection streams after the read of the layer's first mixer, `hc` streams of `n` values per row) and `attn_input` for Qwen4-35B-A3B (the mixed streams the read leaves at `m`, one row of `n` values) |
| Embedding of a token | its row of the table in page-locked host memory, decoded on the host | its row decoded on the host from the mapped file |
| Draft head | the draft plan's (the first rows of the output head on the drafter's device, the draft vocabulary when there is one), in its own layout and products | the output head in the file's layout, the drafter's products |
| Device | the draft plan's: one device, the one that embeds under a tensor split, the last one under a layer split | the part that holds the streams and the head: one device, the mixer of two devices on every layer, the last device under a layer split (which gets the taps of the layers before it), or a device of its own that part drives (below) |

**The selector gets the draft head's logits as they are**, on both pipelines, and adds its own scores to
them. Whether they are scaled or capped first is for the drafter's file to say
(`dflash.logit_scale`, `dflash.final_logit_softcapping`), as in llama.cpp and Strata. Muse Glimmer's
drafter names neither, although the model has both (0.196 and 20), and it drafts better on the plain
logits ([muse-glimmer-strata.md](../experiments/muse-glimmer-strata.md#writing)). No drafter Ares
fetches names one. A file with either key is refused by name, and `tools/dflash-gguf.py` refuses a
config that names one, in `dflash_config` or at the top level.
`the_dflash_drafter_reads_the_heads_logits_without_the_models_scale_and_cap`
(`crates/model/tests/muse_glimmer.rs`) holds the best logits of every draft position, the selector's
scores of the first and the drafts to the CPU reference on a made-up model with both. The logits and the
scores tell the two apart; the drafts of that model are the same either way.

A mixture with a DFlash drafter does not read prompts layer by layer: the drafter reads the tap
of a step's rows.

**Inject.** A tap goes through its share of `fc` as soon as the model's layer gives it (the fusion
is split into one matrix per tap at load), so no tap is kept. After the model's last layer the sum is
normed and every layer's key (per-head norm, rotary turn) and value are written into the ring of the
row's sequence.

- Every row of every step is injected: prompt rows, replayed rows, and a window's draft rows.
- The ring has `2048 + max(block, window rows)` cells per layer and slot, position `p` in cell
  `p mod cells`. A rejected row's cell lies at or past the newest token, which the next pass does
  not read, and maps to no cell the pass reads; the row accepted there later overwrites it. This
  avoids keeping taps across steps, at the cost of fusing rejected rows (the weights are read once
  for all rows of a step either way).
- The host keeps, per slot, which positions its ring holds since the sequence took it. A segment
  that does not continue them (a new sequence, one resumed from the prefix cache) starts it again,
  and a pass reads no cell before that.

**Pass.** In the step that only drafts: the newest token's row and the mask token's row (decoded
once at load) are uploaded with the pass's records. The matrices of a type with a device layout (the
K-quants, Q8_0 and the others of [kernels.md](kernels.md#the-device-layout)) are rearranged into it
at load, on a device with the kernels for it, and multiplied with f16 activations: on CUDA by the
few-row kernels up to 16 rows (a window of a sequence, which reads the weights once) and above by
the shapes with f32 sums, the same bits for a row in any batch; on Vulkan by the kernels of the
device's table. The matrices of the other types (the BF16 ones of Muse Glimmer's convolutions), and
all of them on a Vulkan device without cooperative matrices, stay as the file stores them, on the
decode kernels with 8-bit activations up to 8 rows. The head is the model's. The best 16 per row,
the selector's gate, the scores and the walk are kernels of `kernels/dflash.cu` and
`shaders/dflash_*.comp`. Vulkan runs each of the top, the attention over the window and the selector
in one stage, so none of them needs a scratch there (`DflashKernels::top_scratch_bytes` and
`attend_scratch_bytes` are 0). On CUDA the best 16 are found in two stages: a block per chunk of
2048 columns of a row keeps its best 16 (`ares_dflash_top_part`: each warp takes 256 columns in its
lanes' registers), and a warp per row takes the best 16 of the chunks' candidates
(`ares_dflash_top_merge`). Under the strict order of value, then column, the best 16 of a row are
one list however the row is cut, so the result is exact (`the_top_is_the_exact_top_with_ties` in
`crates/cuda/tests/dflash.rs`, against a sort on the host, with ties, infinities and chunk edges).
The selector's scores of each position need only the candidates of the position before, so
`ares_dflash_lattice` is a block for each position and sequence (it decodes the table rows it needs,
and sums the rank in order), and `ares_dflash_walk` follows with a warp for each sequence, which
walks the lattice position by position and stops after the window's drafts. The result is the
single-kernel selector's bit for bit (`the_lattice_and_walk_are_the_select` in
`crates/cuda/tests/dflash.rs`: the lattice, the tokens and the drafts; the shares to 1e-5, the
device's `__expf`). The drafts go into the step record's token array and the step's list at the
window's place.

**Only the positions a window takes.** The layers run the whole block, because the drafter's
attention is not causal: every row of the block reads every other, so a row's hidden state depends on
the mask rows after it. Nothing after the layers does. A window takes at most `wanted` drafts (the
links its record has room for: at most 7 of a block of 8, at most 7 of Muse Glimmer's 15 for a window
of 8 rows), and the walk reads the lattice from position 0 on and stops after them; the best-first tree
of a window of `wanted` nodes has no node deeper than `wanted`, and a node of depth `d` reads the
lattice at position `d`, so no node that can still be taken reads one past it. `pass_layers` therefore
takes `positions` = the most `wanted` of the pass's windows (at least 1), and the final norm, the head, the
best 16, the gate, the lattice, the walk and the tree run for those rows of each block and no more.
A window drafts what it drafts in a pass of whole blocks: its hidden rows, its drafts, its shares and
the nodes of its tree are the same bits (`a_window_takes_only_the_positions_it_wants` on the made-up
drafter; the first `take`s of a real drafter's pass in
`the_drafter_on_the_device_drafts_what_the_reference_drafts`, Flash-Next's, the 27B's and the 35B's
to the bit). Two things move a bit with the rows of a pass, as they already do with the number of its
sequences. A head in the device layout gives a row the same bits in any batch (the 27B's and Muse
Glimmer's do); a head in the file's layout multiplies more than 8 rows on the tile kernels. And a
selector gate that is a BF16 matrix (Muse Glimmer's) multiplies up to 8 rows on the decode kernels, with
exact activations, and more on the tile kernels, with activations rounded to f16: a window of fewer
than 9 positions gets the former where the block's 15 had the latter, and its shares (and a tree's
chances) differ in the fourth digit (the test allows a percent). The pass costs what its windows
take: the load's price of the drafter by drafts follows it.

**Memory**, on the drafter's device, in its ledger before the pool is sized: the weights in the
device layout where their type has one (the file's bytes, rows rounded up to 16) and as the kept
file stores them otherwise; the ring (5 layers x 2064 cells x 8 heads x 128 x K and V in f16 = 42
MiB per sequence slot); the scratch (the pass of every slot at once, the head's logits for 7 rows
per slot and the candidates of the top's chunks, 8 bytes each, 16 per chunk of 2048 columns of a
row, the attention's partial results, 528 bytes a query and chunk of 256 cells: 2.4 MiB a slot on
Muse Glimmer and 1.1 MiB on the 27B drafter, the fusion of the widest step). The plan counts all of
it; a start that cannot fit is refused by the ledger with what holds the device. The load measures
for the drafter's own matrices what the model's load has not (the kernels of a type that has no
table yet, so every type of a mixture's drafter, whose model keeps the file's layout, and the
few-row launches of each shape; 258 ms for Muse Glimmer's 6 shapes and 288 ms for the 27B drafter's
10 on the RTX 4070, and 16 to 96 MiB of the device's memory for the probe matrix of a table, freed
at once) and says so in the log: "device N: DFlash drafter: 40 matrices in the device layout, 6
shapes ...", under the drafter's own device when it has one. The file form of a matrix that is being
rearranged takes the arena's tail; one that lies too near the end gets a buffer of the file form's
size (70 MiB for the 27B drafter's last Q6_K matrix) until it is placed.

**Several sequences at once.** A step's rows of every sequence go into their rings in one inject
(each row at its slot), and a step that only drafts takes every window that asks for the drafter's
drafts in one pass: the block of each window is its rows of the pass, one after the other, and the
records name each window's slot, position and place in the list. Each row reads only its own
sequence's cells and its own block, so a window drafts in a pass of four what it drafts alone
(`several_sequences_in_one_pass_draft_what_each_drafts_alone`): its hidden rows to the bit while the
pass has at most 8 rows, whose products run on kernels that give a row the same bits in any batch.
A wider pass of the matrices in the file's layout (the BF16 ones) multiplies on the tile kernels,
whose sums run in another order; a difference below a float's last bit can turn an activation's
rounding to 8 bits and move the next product by one step of them. With four windows of three rows,
three windows were 1e-6 apart and the fourth 4.3e-3 at the most, all with the same drafts; the test
asks for a percent there, as of the device against the reference. The matrices in the device layout
are the same bits in every batch (the products take the shapes with f32 sums: 0 apart in the test's
two and four sequences).
On both cards the 35B's drafts gained 18 % at one request, 13 % at two and nothing at four, and
Flash-Next's 71 %, 26 % and 6 %
([measured](../experiments/speculation.md#dflash-for-several-sequences-at-once-measured-2026-12-16)).

**Trees.** Every drafter can offer a best-first tree per window. DFlash grows its lattice tree on
the device (`ares_dflash_tree`; the CPU `dflash::grow_tree` is the reference it is checked
against); the MTP block builds `dflash::mtp_tree` from the candidate picks and logits of its links
on the host; the n-gram drafter
walks its suffix automaton's outgoing transitions from the longest matched context, at most four
children a node, by the corpus's acceptance table (`NgramDrafter::draft_tree`). One row carries one
node, and a node costs one verification row, so the conductor offers a tree prefix by path chance
with no leaf-path duplication. After the model's draft pass it lends unused draft-row room to
tree-capable windows (DFlash asks for every link that room allows since its pass is fixed cost, the
MTP block since its bars end the chain),
then offers the tree and the chain of the same window to the scheduler in one currency and cuts
the result to the rows the round grants.

A verified tree is a single record segment: row 0 is the newest token and rows 1.. are the
selected nodes best first (`conductor::tree`, `RecordWriter::tree_rows`). The record carries a
parent row per row and a depth-first traversal step word (`node | restore << 16 | save << 24`);
the step's trees share at most `(rows - 1) / 2` branch states (at most 255, the 8 bits the step
word has), indexed across the trees of the step; the conductor fits each tree of a step against what
the trees before it left (`parts_of` for the n-gram's trees, `verify_lengths` for a model drafter's),
so a step of many bushy trees verifies the last ones as chains and never writes a record that needs
more.
Attention plans each row over the canonical cells
before the window and its ancestor rows only (`kv::tree_row_cells`); the recurrent delta rule
walks the DFS schedule and saves/restores a branch state in a device scratch buffer; conv, n-gram
and indexer rows walk their parent rows directly. The tree walk keeps more values alive than the
row walk (on an RTX 4070 213 and 198 registers a thread against 167 and 168), so the delta rule
has its own window kernel for it (`ares_delta_tree_*`, `layer_delta_tree_*.comp`), launched only for
a step that has a tree segment; every other step runs the window kernel without it, with the
registers it had before trees. The accepted path commits its kept K/V rows at
canonical cells (`commit_tree_kv`), its recurrent/conv/ngram/indexer inputs through the path-row
table (`Commit::path` in the record and the host commit record), its MTP follow keys and carry,
and its DFlash ring taps at canonical positions (`TreeInject`); mixture n-gram table reads use
each node's ancestor context and settle the accepted path's tokens. Sketched trees outside the
sparse attention's dense limit stay chains. On mixtures the store keeps, per token, the experts of
the first two MoE layers its route records saw, and the conductor tells it the tree's drafted
nodes before the verifying step begins.

The server always asks for trees (`plan::SERVED_TREES`, passed as `Options::trees`): every step chooses between a tree and the greedy chain of the same pass in one currency, so a tree is taken only where it pays, and the trees cost a few MiB of branch state and K/V. The model crates keep `Options::trees` so that a measurement can switch them off (`qwen35_run --no-trees`): every drafter then offers its chain and no tree-only memory is allocated. Alternating tree/chain runs and their numbers are in
[`../experiments/draft-trees.md`](../experiments/draft-trees.md).

### Under a layer split

A drafter is on the last device, with the output head and its first rows, on CUDA and on Vulkan
(`pipeline/handover.rs`). Some of its target layers are on the devices before. Their taps travel
over the lane that hands the residual on:

- **Before the residual.** Each device before the drafter's takes the taps of its own layers for
  the step's rows in the form the file names (`layer_input`: the residual, for a mixture the mean
  of its streams; `attn_input`: the mixed rows), holds them before they go, and sends them in
  parcels before the residual of the same rows. The order is the drafter's layers: the first
  device's taps first and each device's in the order of its layers. The last device gives them to
  the drafter before its own layers add theirs, so the fusion's sum has the order it has on one
  device. A device in the middle sends on what it receives. A dense step's groups go group by
  group; a mixture keeps its step whole.
- **A dense step of up to 16 rows** may run its blocks as CUDA graphs, in which nothing waits for
  another device: its taps are copied aside and go in one run of rows behind the blocks. A wider
  step's taps go as they are taken. A mixture holds the taps of its own layers of every step until
  they go before its residual.
- **What it costs.** On a dense model a tap is as many bytes as the residual: 5 MiB for 256 rows
  of the 27B. A mixture holds one row of `n_embd` values for each of its own target layers for the
  widest step (the plan counts them on that device); its taps cross as rows of `n_embd` values.
  The receiving device's ring holds a parcel more for each tap that crosses on a dense layer
  split. Parcels hold at most a group of rows (`parcel_rows`; until then a slot held almost two
  groups), so the ring did not grow for the 27B's drafter.
- **The token rows** a pass begins with are decoded on the host from the table in page-locked RAM,
  which the last device reads beside the one that embeds.

Held by `drafters_under_a_layer_split_draft_what_they_draft_on_one_device`
(`tests/qwen35_mtp_runtime.rs`) and by `a_mixture_dflash_reads_taps_of_layers_split_over_two_cuda_devices`
and its Vulkan twin (`tests/qwen4exp_runtime.rs`): the text is the text without drafts, the fused
rows on the last device equal the one-card run's, and as many drafts are accepted as on one device.

**Not built:**

- On a device of its own: the MTP block, the dense pipeline's drafter, a drafter on a device of
  another backend than the model's (CUDA with a Vulkan integrated GPU), and a device the model uses
  too.
- The ring in the prefix cache's checkpoints: a sequence that resumes starts its ring at the resume
  point.
- Sampled drafts: the walk is greedy; the target's sampled picks verify them as any drafts.

**Held to the CPU reference** (`tests/dflash.rs`). With the reference's activations rounded as the
weight kernels round them (`reference::product_like_device`): for the BF16 drafter (Flash-Next)
queries, keys and values equal to 3e-5, attention to 4e-4 (the ring is f16), the feed-forward
input to 2e-3, and after five layers the hidden states to 0.2 %. The K-quant matrices of the other
drafters are in the device layout, whose weights are f16 with the scale and minimum of a group
rounded to f16 first, so a product is 1e-3 from the reference's (the f16 activations are
rounded the same): queries, keys and values within 1e-3, attention within 2e-3 (27B and Muse
Glimmer) and 3.3e-3 (the 35B's, whose softmax is sharper; the test's bound for a drafter in the
device layout is 4e-3 for attention alone, the other bounds are the old ones), the hidden states after five layers
0.4 % (27B), 0.5 % (Muse Glimmer) and 1.1 % (35B); the 8-bit activations of the decode kernels
they replace left 1.4 %, 3.1 % and 1.7 %, because rounding to 8 bits is the coarser one. Every
draft of a pass is the reference's, and 15 to 16 of the 16 candidates per position are shared.
Muse Glimmer's drafter (a block of 16; Q4_K matrices and BF16 convolution projections) is held
the same way: the reference rounds the activations of a float matrix to f16 as the tile kernels
read them, layer 0 is within 1e-3 and the hidden states after five layers 0.5 %
(`ARES_TEST_DFLASH_GLIMMER`).
On a Vulkan device without cooperative matrices everything stays in the file's layout and the
reference rounds to 8 bits; where such a device has no int8 kernel for a prompt's rows, they are
rounded to f16 on their way into the ring, and the test lets attention be 3 % apart there.

### On a device of its own

`--draft-device <DEVICE>` (`Mixture::with_draft_device`, `pipeline/away.rs`) puts a mixture's
DFlash drafter on a device the model does not use, and the first load puts it there where that is
measured faster (below): its weights, its ring, its scratch and a copy of
the draft head (the first rows of the output head in the head view's order, as the file stores them,
and their tokens) lie there. The runtime does not know the device: the thread of the device with the
head drives it, with a stream, kernels and books of memory of its own. Two lanes of the backend
(`ares_gpu::Lane`) connect the two devices: peer copies where each reaches the other's memory,
page-locked host memory between them otherwise.

- **Taps.** The tap hook takes the tap's rows on the head's device: the mean of the streams, or
  the copy of one stream. A step of up to 8
  rows, which may run as recorded CUDA graphs, keeps them in rows of every tap at fixed addresses
  (a row of `taps x n_embd`), and they go in one parcel after the model's last layer: nothing in
  a graph waits for the other device. A wider step's tap goes in pieces of up to 1 024 rows as
  soon as it is taken, and the drafter's device takes its share of the fusion of each piece at
  once. The drafter's device fuses the taps and injects the rows; the model's step waits on its
  device only for the drafter's device to have read the piece before the last.
- **Pass.** In the step that only drafts, the pass runs on the drafter's device with its copy of the
  head; the drafts go to its own list (the step record's tokens are not written: nothing reads them
  in a step that only drafts) and back to the head's device by the other lane before the step ends,
  where the runtime reads them as it reads any model drafts.
- **Order.** The host waits for the drafter's device only before it writes host memory the
  drafter's earlier work reads: the records of a step and of a pass, which the drafter's device
  copies at the start of its share of a step, so the host waits for that copy of the step
  before, not for the step's fusion and inject.
- **Memory.** The head's device books the rows of the taps of a step of 8 rows and a piece of a
  wider step's tap (10.4 MiB for Flash-Next's drafter, `away_bytes`); the plan keeps them and 32
  MiB for the kernels and the lanes there in place of the drafter. The drafter's device has its
  own books, started from its room when the drafter opens: two pieces of the lane, the copy of
  the draft head, the drafter's weights, ring and scratch. A drafter that does not fit is
  refused with what holds the device.
- **At load** (`load/drafters/away.rs`, `survey.rs`). Where `--devices` leaves a device of the load's
  backend unused (on Vulkan a discrete one) and `--draft-device` is not given, the first load with
  these options compares the DFlash drafter alone there and beside the head, among the other lineups
  or, where `--drafters dflash` names it, by themselves
  ([Models by name](models-by-name.md#chosen-by-measurement)). It is measured there first, on the
  unused device with the most room, and goes there where it is surely faster. With the MTP block it
  stays beside the head: the block is not built for a load whose drafter is elsewhere. A
  device of a GPU the model is on is not unused: Vulkan lists one card once for each driver that
  runs it (RADV and AMDVLK), under two numbers with the same `deviceUUID` and PCI address, and
  `with_draft_device` refuses it by its UUID as it refuses the model's own number.
  `--draft-device head` keeps it beside the head and measures nothing, `--draft-device <DEVICE>` puts it there. A load with the
  drafter there that fails (the device lost room to another program since the verdict) is loaded
  with it beside the head, and only a load that fails there too goes without drafters and without
  the option; a DFlash drafter the plan leaves out (a fetch that failed, a kept `none`) takes
  `--draft-device` with it. `drafters::check` takes the option for the official drafter before
  it is fetched (a promised drafter), and refuses there what the load would refuse once it is
  there: the official MTP block on a device of its own, the option with no DFlash drafter. With
  the model on the RTX 4070 and the drafter on the RTX 3060, the 4070 held 1.3 GiB more expert slots for
  the 35B and 1.5 GiB more for Flash-Next, which decoded 25 to 36 % and 28 % faster ([two-cards.md](../experiments/two-cards.md#a-dflash-drafter-on-a-card-of-its-own-measured-2026-12-16)).
