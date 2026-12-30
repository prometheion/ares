# Structured output

A request's reply can be held to a rule: a GBNF grammar, a JSON schema, or the grammar the server
writes for tool calls ([API](api.md#tool-calls)). The rule becomes a token mask per row, which the
sampler applies like any other mask ([Sampling](sampling.md)). A reply follows the rule from its
first bound token to its last, or the request ends in an error.

## The hook

A request may carry a `TokenFilter` (`Runtime::submit_filtered`). Before each step the conductor
asks it, for every wanted row, which tokens may follow the reply and the drafts before the row,
and writes the answer as a mask into the step record. The filter may also say how many of the
drafts it allows, and that it has failed.

A request with a `Structure` (`ares-api`) gets a filter the runtime makes. A structure is a rule
(GBNF, a JSON schema, or Lark), where in the reply it starts to bind, and optionally a trigger and
an interrupt (below).

## The engine

`ares-grammar` wraps llguidance (MIT, 1.9, vendored and patched in `vendor/llguidance`; see its
ARES.md; `Cargo.toml` leaves out its C interface's thread pool). It is an Earley parser over lexemes found by a
lexer built on derivatives of regular expressions, and computes the mask by walking the
vocabulary's trie.

It fits because it takes the vocabulary as bytes per token, which `Model::piece` gives, and needs
nothing else. Control tokens are empty, so no grammar allows them; end tokens are allowed exactly
where the grammar can end.

Reading the vocabulary (248,320 tokens) takes about a second. The runtime does it on its own
thread at start; a request with a structure that comes sooner waits for it. Compiling a grammar
takes one to two milliseconds.

## Kinds of rule

| Field | Rule |
| --- | --- |
| `grammar` | GBNF as llama.cpp reads it: `root`, literals and classes, groups, `*`, `+`, `?`, `{m,n}`, `.`, `<[id]>` and `!<[id]>` tokens, comments, the same line rules; groups, sequences, alternatives and repetition chains nest at most 128 levels deep. Translated to the engine's Lark syntax; a syntax error gives line and column. Left recursion, which llama.cpp refuses, works |
| `json_schema`, `response_format` | the engine's JSON compiler, in llama.cpp's way: unknown keywords are left out (the engine's default would refuse them); white space between parts is llama.cpp's (one space, or line breaks and an indent of up to 20, so a model cannot fill its reply with blanks); `$ref` is followed inside the schema, a remote one is refused (nothing is fetched). An empty schema is any object, as llama-server reads it |
| Lark (`Shape::Lark`) | the server's own grammar for tool calls; no request field sets it |

## Where the rule starts

A model that thinks is free while it thinks. The server knows the format from the template
(`ThinkingFormat`) and sets `Start`:

| Prompt | The rule binds |
| --- | --- |
| The template has no thinking, or the prompt closed the block (thinking off) | from the first token |
| The prompt opened the block (`<think>\n`) | after the closing tag |
| The template writes nothing into the prompt | either the opening tag followed by reasoning, or the rule from the first token |

llama-server does this for `response_format` and `json_schema` (it builds the grammar around the
reasoning parser) but binds a plain `grammar` from the first token, which keeps a thinking model
from thinking. Ares binds all three after the reasoning; `enable_thinking: false` gives the other
behaviour.

The answer starts at the token after the closing tag. The blank line the template writes there is
not allowed to the model. A closing tag that shares a token with the start of the answer is not
checked against the rule for the rest of that token.

`crates/server/tests/gpu/real_structured.rs` (the synthetic small model, or a real model named by
`ARES_TEST_API_MODEL`): the thinking under a `response_format` is the thinking of the same
request without one, character for character, and the answer obeys the schema. When the thinking
ends is the model's business: greedy, the model is given the closing tag's token with a bias, the
least step of a ladder with which the reply ends by itself.

## The end of a reply that thinks

A structure without a trigger binds every reply: `response_format`, `json_schema`, `grammar`, and
the tools' rule with `required` or a named function (through its own rule or the interrupt's).
Such a reply may not end while it thinks:

- The mask of a reasoning row is every token but the end tokens, and a draft that would end it
  there is cut.
- The sampler writes that mask as bans on the end tokens (`RequestSampler::row`), which the device
  draws the same with: a few entries instead of a word per 32 tokens.
- These rows count as free for the model's drafts (`Guide::free_rows`) whatever the structure: the
  chain is asked for while the reply thinks, with an interrupt (`required`, a named function) as
  without. The window ends at the closing tag or at the interrupt's text, where the rule binds.
  (Until #142 the thinking of `required` stayed bound and took only the n-gram drafter's drafts.
  Measured A B A B, greedy, 8 thinking prompts each as `required` and as a named function,
  production's Qwen4-35B-A3B preset on the 4070 alone, one sequence: 110.3 and 107.6 tok/s before,
  133.9 and 131.3 after (medians of the 16 requests of a run), drafts accepted per token 0.30
  (`required`) and 0.38 (named) before, 0.58 after. On the 27B at production settings: 48 tok/s
  against 80-86.)

With a trigger (`auto` tools) a reply need not reach the rule and may end in its reasoning.
llama-server reaches the same for a schema with a grammar over the whole reply. A reasoning that
runs into the token limit still ends with `length`.

## A rule on a trigger

A structure may name a trigger. The answer is then free from where the rule would start until its
text contains the trigger, and the rule binds what follows. A reply that never writes the trigger
stays free to its end, and the rows before the trigger carry no mask.

The rule is checked from the token after the one that completes the trigger, as after the closing
tag: what that token holds after the trigger is not checked. The tags in question are tokens of
their own in the supported models' vocabularies. This is llama.cpp's lazy grammar, used for tool
calls. No request field sets a trigger.

## A text that ends the reasoning

A thinking model may write what belongs after its reasoning without closing the reasoning first:
the marker that opens a tool call. A structure may name an `Interrupt`: a text, and the rule for
what follows it.

- While the reply thinks, the guide looks for the closing tag and for that text. Whichever comes
  first ends the reasoning.
- After the text, the interrupt's rule binds from the token after the one that completes it, as
  after a trigger.
- After the closing tag the structure's own rule and trigger apply as without an interrupt; a
  trigger that begins in the closing tag's token is seen.
- The guide compiles the interrupt's rule beside the structure's (one grammar when they are the
  same) and refuses an empty text.

No request field sets an interrupt; the server writes one for the tools of a request
([API](api.md#a-call-inside-the-thinking)).

## Drafts

The text with drafts is the text without. Every row of a window gets the mask of its own path, so
a draft the rule forbids is never the pick of the row before it and is rejected whatever happens.

**N-gram drafts.** The conductor also cuts a forbidden draft, and the ones after it, from the
n-gram proposal before the window is chosen (`TokenFilter::admitted`), so those rows are not paid
for. A test with runs of one letter has every verified draft accepted, against 74 of 119 without
the cut.

**Forced tokens** (one token allowed) are not offered as drafts: that would be a third source with
a chance of one. Not built.

**The model's drafts.** The MTP block's tokens are not known when the record is written, so the
rows of a window that takes them carry no mask. For rows the rule leaves free that is exact. Most
rules are free for most of a reply (the reasoning before a schema or grammar; with callable tools,
the reasoning and the text before the trigger), so a request with a rule takes the model's drafts
whenever the next token is free, and only n-gram drafts while the rule binds.

Where the rule starts to bind inside such a window is found when the picks are back
(`TokenFilter::free_rows`, which a `Structure` answers from the reply's phase,
`Guide::free_rows`):

1. The token that makes the rule bind (the last token of the closing tag or the trigger) was
   picked by a free row and is taken.
2. The rows after it needed a mask, so their picks are not the request's; their cells are cut, as
   rejected drafts' are.
3. That token is the newest token of the next window, whose first row has its mask. Its row is
   computed a second time: the cost of a binding token inside a window, once per phase.

The devices are not involved: they get the count of accepted rows from the host as for every
window. A filter that does not say which rows it leaves free is taken to bind every row.

**Not built:** model drafts under a bound rule. A window verified without masks could be kept as
far as each pick is a token its row's mask allows, which the host can work out afterwards. That is
exact for a greedy row, not for a sampled one, whose cuts (top-k, top-p, ...) are made within the
tokens the mask leaves.

<details><summary>Tests and numbers</summary>

**Host** (`crates/runtime/tests/free_drafts.rs`: the synthetic model, text that never repeats, an
MTP block right nine times in ten, windows of 8 rows, a step priced at 3 ms plus 0.03 ms a row and
0.3 ms a chain link):

| Reply | Block drafts accepted | Steps |
| --- | --- | --- |
| 310 free tokens and 6 bound | 255 | 60 |
| 310 free tokens and a call of 42 | | 89 |
| the same 310 tokens without a rule | 255 | 55 |
| without drafts | | 316 and 352 |

The same file puts the binding token at every pick of a window in turn, for both kinds of rule,
and has a filter that is free and bound in turn, after which the drafts come back.

**Devices, synthetic model**
(`a_rule_that_is_free_in_stretches_takes_the_models_drafts_on_every_placement` in
`crates/runtime/tests/gpu.rs`: a rule that binds the last three of every 7, 10 or 13 tokens, on a
second runtime whose MTP block has seen the reply): of 150 tokens, 22 to 30 windows took the
block's drafts and 56 to 92 of them were accepted; the reply is the one without drafts.

**The 27B on both cards** (`the_27b_calls_the_same_with_drafts_and_without` in
`crates/server/tests/gpu/real_tools.rs`, one run each, not a benchmark): a request with tools whose
reply thinks and then calls (100 tokens) had 57 block drafts verified and 40 accepted, beside 32
and 29 n-gram drafts, and was the reply without drafts token for token; 84 tokens a second against
31 without drafts. A reply that is a call from its first token (thinking off) takes no block
drafts: 20 of 27 and 37 of 37 n-gram drafts were accepted.

</details>

## Cost

Host time on the Qwen3.5 family's vocabulary, one core
(`cargo run --release -p ares-grammar --example mask_cost`):

| Work | Time |
| --- | --- |
| reading the vocabulary, once per runtime | 0.5 s |
| compiling a moderate JSON schema (eight properties, a pattern, enums, a nested object, an array) | 0.7 ms |
| a step's mask along random walks through it | median 1 µs, 61 µs at the 90th percentile, 1.9 ms at most (a step that opens something new) |
| `json_object` | median 2 µs |
| llama.cpp's `json.gbnf` (read a character at a time, as in llama.cpp) | 6.8 ms a mask, 1.2 ms to compile |
| a GBNF grammar of a few literals | 3 µs a mask |
| a string argument of a call with `maxLength: 4000` | median 0.009 ms (a plain string 0.005 ms), and 0.05 ms to take a token; 2.2 ms before #141, and still 2 ms in its last 128 characters and for a bound under 256. A counted repeat is another state at every character, and with the negations that keep the closing tag out the engine's slicer cannot apply; the cursor makes the masks far from the bound from a twin grammar without it ([experiment](../experiments/grammar-counted-strings.md)). A quoted JSON string with the same bound takes 0.05 ms, `minLength` alone costs nothing |

The mask is worked out on the conductor's thread before the step is launched, one row after the
other, so it adds to the step. Working it out during the device's step (as vLLM does) is not
built; it would hide a character grammar's 6.8 ms behind a large model's step. Merging rules that
are one lexeme (a quoted string) into regular expressions was tried and gave nothing for
`json.gbnf`, whose string rule ends in optional white space.

On the device the mask costs a pass ([Sampling](sampling.md#cost)). Through the server, the synthetic model
on the RTX 4070 wrote 400 tokens under a JSON schema at 412 tokens a second and 400 tokens of free
text at 415 (`the_grammar_costs_what_the_mask_costs_per_step` in
`crates/server/tests/gpu/real_structured.rs`, best of three).

## Errors

- A grammar or schema the engine refuses is a 400 that names the field and the problem.
- A number of a schema that the engine cannot hold is a 400 that names it, for a schema of the
  request and for a tool's arguments (`numbers.rs` in `ares-grammar`). The engine reads numbers as
  doubles, so an integer past 2^53 in `const` or `enum` would be written as another one; it
  negates integer bounds unchecked, so a `maximum` below the 64-bit integers would overflow the
  stack and end the server; and it follows every remainder of a `multipleOf` with no limit on its
  first step, so together they may be at most 2^20 (without the decimal point), counting the
  different values over all the tools and arguments of a request once. A `minimum` at or below
  the smallest 64-bit integer is moved to the least bound the engine holds, 1024 above it.
- Copies made by `allOf`, `$ref` beside keywords and merged `anyOf`/`oneOf` options, and patterns
  merged into one string, are bounded inside the patched llguidance and the patched derivre
  behind it (`vendor/llguidance/src/json`, `vendor/derivre/src/relevance.rs`, see their ARES.md):
  copied schema bytes past 100 MiB (`max_copied_bytes` in `SchemaBuilderOptions`) and one `And`
  derivative of merged patterns past 4096 branches are refused with a 400 that names schema
  copies or schema patterns. Measured on 2026-12-30 under `prlimit --as=8589934592`: the
  24-pattern tail shape is refused in 3 ms and 0.3 MiB (it took 2 GiB before), and merged
  patterns such as `two_long` and 25 simple patterns compile; the worst input took 797 MiB and
  4.9 s (300 tools of 700 chained definitions, refused after their grammar passed 500 000
  symbols), and `bigreq.json` (200 000 required names) is refused in 0.1 s. Comparing
  `patternProperties` costs the cube of the count in each object, 32 << 20 over one schema; 65,
  80, 100 and 200 in one object compile, `pp64ref` and `pp64ref3000` are refused in about 1.7 s,
  `ppall300` in about 1.9 s, while 64 in each of a thousand objects is refused as too many to
  compare. An object with more than 21,845 required members is refused before ordering them, and
  the sum over the tools of one request is not bounded by the patternProperties check.
  At most two grammars compile at once in a process, also when clients leave: the server bridge
  takes an async semaphore of two inside `hand_over` before its `SUBMISSIONS` turn, only for
  requests with a structure, and holds both permits in the blocking closure until the compile
  has ended and the prompt is tokenized. `CallRule::lark()` runs on a blocking thread (300 tools
  took 94-167 ms in release).
- `grammar` together with `json_schema` or `response_format` is a 400 (llama-server silently takes
  one).
- If the engine fails mid-reply (it ran out of the fuel it gives a grammar, or the grammar allows
  no token and the model has no end token), the request ends with an error and the text is not
  sent.
- `ignore_eos` does not make a whole reply an error: where the rule allows only the end, the row
  is sampled without the ban (`RequestSampler::row`) and the reply ends with `stop`.
