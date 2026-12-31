# The APIs

What a request means on each route, and where Ares differs from llama-server and the APIs it
follows. The routes and the server's code are in [Server](server.md); sampling fields in
[Sampling](sampling.md); grammars and schemas in [Structured output](structured-output.md).

Messages and Responses are served as the chat request that asks the same: their module writes
the body into a chat body, and from there it is the chat route's path (one reader, one engine
request, one prefix cache, one rule for calls, one end when the client leaves). `generate.rs` is
that core:

- `prepare` applies what a parsed chat request says about thinking and tools, fills the model's
  defaults, and returns the sorter of its reply;
- `Generation::start` hands the request to the engine;
- `Generation::next` gives the reply as pieces (reasoning, content, a call's start, fragments of
  its arguments) and its end (reason, usage, timings).

A route of another API calls these and writes the pieces in its own format.

## Every route

- **Timings.** Every answer of the OpenAI routes has `timings` with llama.cpp's fields: prompt
  tokens and time, generated tokens and time, drafts proposed and accepted. `timings.prompt_n`
  counts the computed tokens. The final message (or the last event of a stream) adds
  `token_hash`, a hash of the reply's token ids.
- **Drafts.** `"draft": false` switches drafting off for one request. The two replies, with and
  without drafts, are equal and are compared by `token_hash` (see
  [Speculation](speculation.md#the-text-with-drafts-is-the-text-without)).
- **Prefix cache.** Always on. `usage.prompt_tokens_details.cached_tokens` says how much of the
  prompt came from the cache (as OpenAI writes it).
- **`n` completions** are `n` requests that read the prompt once. Each copy of the request lives
  only until the engine has its tokens, the last completion takes the request itself, and the
  splitters of their tool calls share one map of the tools' schemas: a large prompt or a large set
  of tools is not held `n` times, nor while the replies run.
- **Probabilities** of the tokens come back streamed or not ([Sampling](sampling.md#probabilities)).
- **Structured output.** `grammar`, `json_schema` and `response_format` on chat and completions; a
  model that thinks is free while it thinks.
- **A field the server does not hand to the engine is refused by name, never ignored**: images
  without `--mmproj`, and the sampler's limits (a penalty or DRY window above 1024 tokens, a DRY
  allowed length above 1024, more than 20 alternatives, `min_keep` above 1, adaptive-p).

<details><summary>HTTP costs nothing measurable (2026-11-11)</summary>

Qwen3.8-27B on both cards: 79.2, 75.3 and 78.8 tokens per second for German, English and code
through HTTP, the same as without HTTP; the first token after 76 to 121 ms; two requests at once
at 63 tokens per second each.

</details>

## The defaults of a model's requests

`crates/server/src/defaults.rs`. A model has its own value for every sampling field a request may
leave out, and its own limits on reply length. They are model options: on the command line and
as preset keys, in `[*]` or a model's section, with the usual precedence. An option has the
field's name with dashes and takes the field's range.

| Options | Request field |
| --- | --- |
| `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--typical-p`, `--top-n-sigma` | `temperature`, `top_k`, `top_p`, `min_p`, `typical_p`, `top_n_sigma` |
| `--xtc-probability`, `--xtc-threshold`, `--dynatemp-range`, `--dynatemp-exponent` | the same with underscores |
| `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--repeat-last-n` | the three penalties and their window (at most 1024) |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breakers` | DRY; the breakers are a JSON array of strings |
| `--mirostat`, `--mirostat-tau`, `--mirostat-eta` | mirostat 0, 1 or 2, its target and rate |
| `--samplers` | the samplers that apply and their order, comma-separated; penalties and DRY first |
| `--seed` | the seed of a request that names none |
| `--reasoning-budget-tokens`, `--reasoning-budget-message` | the thinking budget ([below](#the-budget-and-the-loop-guard)) |
| `--reasoning-loop-tokens`, `--reasoning-loop-period`, `--reasoning-loop-passages`, `--repeat-run-tokens` | the loop guard ([below](#the-budget-and-the-loop-guard)) |
| `--max-tokens` | the limit for a request that names none (`max_tokens`, `max_completion_tokens`, `max_output_tokens`, `n_predict`) |
| `--max-tokens-limit` | the most tokens of any reply |

- A request's own value always holds, also one that switches a sampler off (`top_k: 0`). A field
  left out or `null` takes the option or preset key, else the main model file's
  `general.sampling.*` key, else the engine's own ([Sampling](sampling.md)).
- The defaults are filled where every generating route takes its model (`generate::prepare`), so
  they hold on all four routes, also for a field the route's API lacks (a Messages request gets
  the model's `min_p`).
- A logit bias, `ignore_eos`, the probabilities to report, `n` and stop strings have no default.
- `--seed` makes requests that name no seed reproducible, the one way to that on Messages and
  Responses. The `n` completions use the seed and the ones after it. `seed: -1` asks for a draw of
  its own.
- The main model file's four `general.sampling.*` keys (`temp`, `top_k`, `top_p`, `min_p`) are
  read at every load, in `spawn_blocking` off the models' lock, into `Defaults::sampling` under the
  options (`defaults::from_file`), with the result put in under a short lock before the model
  counts as loaded. Any GGUF number type is accepted; `top_k` below 0 is 0 (off). A value outside
  its option's range is left out with a warning naming the key, value and reason; any other
  `general.sampling.*` key is named once as not taken; the load goes on. Only the main model's file
  counts, not a projector's or a drafter's. The load logs one line with what came from the file, or
  that the file names none.
- llama-server's names are answered in a preset with the Ares name: `temp`, `typical`,
  `top-nsigma`, `dynatemp-exp`, `mirostat-lr`, `mirostat-ent`, `dry-sequence-breaker`,
  `sampler-seq`, `s`, and `n-predict` (`max-tokens`).

**One set.** Strata and TensorFold keep two sets per model, for thinking and non-thinking replies,
after Qwen's model cards. Ares keeps one. The one value the card sets differently (presence
penalty 1.5 without thinking) made scripts without reasoning break twice as often in production.
A second set would be more keys of the same kind, filled in the same place, where the server
already reads what a request says about thinking.

**The length of a reply.** Two options for two questions:

| Option | Question | Like |
| --- | --- | --- |
| `--max-tokens` | the limit of a request that names none (or llama.cpp's `-1`) | llama-server's `--n-predict` |
| `--max-tokens-limit` | the most of any reply; a request asking more gets this; a request naming none gets `--max-tokens`, else this | KoboldCpp's `--genlimit` |

A default above the limit is refused at start. A request above the limit is served with the limit,
not refused: a token limit is an upper bound, and a refusal would lock out every client that sends
the same large number (the Messages API makes all its clients send one). The response shows it:

- the header `x-ares-max-tokens-limit`, streamed or not;
- a reply the limit cut ends with `length` (`max_tokens` on Messages, `incomplete` with
  `max_output_tokens` on Responses);
- the Responses object says back the limit in effect in `max_output_tokens`, and the model's
  `temperature` and `top_p` where the request left them out.

**Where they show.** `GET /v1/models` has, per model, `defaults` (request field names, values as a
request writes them: `{"temperature": 1.0, "top_p": 0.95, "max_tokens": 96000}`; `max_tokens` is
what a request without a limit gets; a field is the option or preset key, else the main model
file's `general.sampling.*`, on an unloaded model too once its file was read) and
`max_tokens_limit` if set. A field not listed is the engine's own. `/props` shows the same defaults
in force. The start log names them once per model; a model whose file cannot be read yet is told
once at info level, and its line says that its file is read when it loads. A load logs one line
with what came from the file (or that it names none). The start refuses, with file and line in a
preset, a value outside its field's range and a default length above the limit wherever the two
stand.

## Thinking

Qwen3.8 thinks before it answers: the template ends the prompt with `<think>\n`, and the model
writes reasoning, `\n</think>\n\n` and the answer. The server returns the reasoning in
`reasoning_content` (own chunks in a stream) and the answer in `content`. A reply cut inside the
thinking has reasoning and an empty content. An assistant message may carry `reasoning_content`
back, and the template writes it into the prompt.

**Read off the template, never by model name.** When a model is set up, `ares-tokenizer` renders
small conversations and compares the texts, as llama.cpp's autoparser does:

| Function | Renders | Finds |
| --- | --- | --- |
| `ChatTemplate::thinking_format` | an assistant message with and without `reasoning_content`; the prompt's end with `enable_thinking` on and off; a few `reasoning_effort` values | the tag pair and its white space; whether the model continues inside the block or the template closes an empty one; whether the template reads the effort and which values it refuses |
| `ChatTemplate::tool_format` | an assistant message calling made-up tools | the call format ([below](#tool-calls)) |
| `ChatTemplate::system_first` | a system message before and after a user's | whether the template takes a system message only first (Qwen's raise an exception otherwise) |

The result travels as `ares_api::ChatFormat` (`ThinkingFormat`, `ToolFormat`;
`Model::chat_format`, `Engine::chat_format`). The server's `Splitter` sorts the streamed text with
it: it holds back what may still be a tag and the template's white space, and gives the same text
however the pieces are cut. A template with no tag pair has no thinking; its replies stay whole.
The newline the template writes before the closing tag is not part of `reasoning_content`
(llama-server leaves it in, which a non-trimming template would write twice).

**The controls** are llama-server's names and defaults:

| Control | Start | Request | Here |
| --- | --- | --- | --- |
| Thinking on, off, or the template's choice | `--reasoning on\|off\|auto` (`-rea`) | `chat_template_kwargs.enable_thinking`; `reasoning_effort: "none"` or `"off"` | the variable `enable_thinking`; `auto` sets nothing |
| Format of the reply | `--reasoning-format` (`auto`) | `reasoning_format` | `none`: the text stays whole in `content`, from the prompt's opening tag on; `auto`: extracted. `deepseek` and `deepseek-legacy` are refused (no second name for one behaviour) |
| Effort | `--reasoning-effort` | `reasoning_effort`; a string `chat_template_kwargs.reasoning_effort` (Qwen4's card) | the variable `reasoning_effort` (rules below) |
| Earlier turns' thinking in the prompt | `--reasoning-preserve` (on), `--no-reasoning-preserve` | `chat_template_kwargs.preserve_reasoning` | the variable `preserve_reasoning` |
| Any other template variable | `--chat-var` | `chat_template_kwargs` | the variable; `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token` are the server's |
| Thinking budget and the message injected when it is spent | `--reasoning-budget-tokens` (llama-server's `--reasoning-budget`), `--reasoning-budget-message` | `reasoning_budget_tokens`, `thinking_budget_tokens`, vLLM's `thinking_token_budget` (also on Responses), `reasoning_budget_message`; Anthropic's `thinking.budget_tokens` | the guard ([below](#the-budget-and-the-loop-guard)); `-1` is no budget of the request's own |
| End the thinking now | | `reasoning_control` (accepted); `POST /v1/chat/completions/control` with `reasoning_end` | `Engine::end_thinking` forces the guard's end as a spent budget does |

**Effort rules.**

- Refused when the template does not read an effort.
- The template refuses some of the usual levels (`minimal` to `max`); setup finds which
  (`refused_efforts`): Flash-Next `minimal` and `high`, the 27B `minimal`, Qwen4-35B-A3B `minimal`
  and `medium`, Mistral 5 Nano `minimal`, `medium` and `xhigh`. Then `high` (Anthropic's default)
  and `medium` (OpenAI's) mean the template's default; any other refused level is refused by name
  with the levels the template takes.
- The request field wins over `chat_template_kwargs.reasoning_effort`.
- `--reasoning-effort` is settled at load by the same rule: `medium` of the Qwen3.8 presets becomes
  Qwen4's default `high` (logged); `none`/`off` switch thinking off; another refused level refuses
  the load. For a template without an effort, or a model that does not think, the level is unused
  and the log warns (a `[*]` level names every model).
- A level a request names asks for thinking: over a start without it, `enable_thinking` is set.
- A request that turns thinking off sets the variable to null, which removes the start's level and
  any level it names: Qwen4's template refuses `enable_thinking` false beside any level but `off`.

**Also refused:** `reasoning_effort: "none"` when `enable_thinking` does not change the prompt, and
`reasoning_format`, `reasoning_effort` and `chat_template_kwargs` on `/v1/completions`, which has no
template.

### The budget and the loop guard

`crates/runtime/src/guard.rs`. llama-server keeps the budget in its sampler and forces the message
and the closing tag once it is spent. Ares does the same with a rule of the request (a
`TokenFilter`, around the request's own grammar if any). Every reply gets a `Guard`:

- It reads the reply token by token as text and finds where the thinking opens and closes (the
  template's tags; a tool call the model opens inside its thinking also closes it), with the same
  tracker as the usage count (`watch::Tracker`).
- Once the thinking has used the budget (after a split character is whole), the next rows each
  carry a one-token mask: the message's tokens, then the end of the thinking as the template
  writes it (`\n</think>\n\n`). The sampler picks them whatever it draws. A draft that is not that
  token is cut from the window; the rows before are free, so drafts go on there.
- The closing tag's tokens are not counted (as in llama.cpp); the forced ones count as thinking.
- A template without thinking has nothing to bound: a request's own budget is refused there, a
  model default does nothing.

The same guard ends loops, which nobody asks for:

| Check | Default | Effect |
| --- | --- | --- |
| The last `reasoning_loop_tokens` of thinking repeat one cycle of at most `reasoning_loop_period` tokens | 512, 64 | ends the thinking; the answer follows |
| One token `repeat_run_tokens` times in a row in the answer | 256 | ends the reply as a limit would (`length`; Strata's guard, its issue 606). A cycle of several tokens is not cut in an answer: a matrix of zeros is one |
| `reasoning_loop_passages` (a share; opt-in) | off | every 256 thinking tokens from 1024 on, hash every run of 16 tokens in the last 16384 (`repeated_share`); when the share of the last 1024 tokens lying in runs seen three times or more reaches the request's, the thinking ends |

The numbers are the request's (`Sampling::loop_limits`), with the model's options as defaults; 0
switches a check off. The first pair is judged where request and defaults meet (the model's
options at start).

The passage check is Strata's opt-in check (its #728) in idea, not in code: Strata counts 12-word
passages in the text; here passages are tokens, so the check is the same however the text is cut,
and it runs at fixed token counts, so drafts and step sizes change nothing (the guard keeps the
reply's tokens as its log, and a state that ran over drafts rewrites the log's end). It can end a
thinking that quotes itself on purpose, which is why it is opt-in.

Tests: `guard.rs` (cycles of 100 and 200 tokens, a cycle with a word changed each round, text that
does not repeat, the same answers with drafts) and `sampling.rs` in `ares-api`. Real model:
`real_messages`, `a_budget_ends_the_thinking_and_the_answer_follows` (chat and Messages, the budget
and `display: "omitted"`). In a measured run a budget of 24 gave 26 thinking tokens (the budget,
a newline, the closing tag) and then the answer; the omitted thinking sent back counted the same
prompt as the thinking shown.

## The stop string and the thinking of a reply

`crates/runtime/src/watch.rs`. The conductor matches stop strings where it turns tokens into text.
Each request carries a `Watch`, built in `Runtime::start_request`, told every accepted token with
its bytes and every character. The watch matches the stop strings and says which one matched
(`FinishReason::StopString` with its index), counts the thinking tokens, and notes when the
request left the line.

The server names the string: `stop_reason` and `stop_sequence` on Messages; `stop_reason` beside
`finish_reason: "stop"` on the OpenAI routes, as vLLM writes it (only when a stop string ended the
reply).

**Where the thinking is** is read off the prompt: its tokens backwards to the last thinking tag the
template declares. If that is the opening tag (the template opened the thinking, or a continued
message stands inside it), the reply begins inside it. Otherwise the reply may open it with its
first text, white space before the tag apart (the splitter of the reasoning drops it as layout);
an answer that begins with anything else has none. The thinking ends at the closing
tag (its tokens count as thinking) or at a call marker the model opens inside it, if the request's
rule says so (its tokens do not). One `watch::Tracker` follows this over the token bytes for the
usage count and for the guard's budget (which does not count the tags). Every byte carries its
token's number, also where a token cuts a tag, so the count is exact, drafts or not. The usage has
it as `completion_tokens_details.reasoning_tokens` (`output_tokens_details` on Responses);
Anthropic's usage has no such field.

## Continuing a message

A chat request whose last message is the assistant's continues it, as llama-server prefills it,
unless it says `continue_final_message: false` (vLLM's field; `add_generation_prompt: false` says
the same). On Messages a last assistant message is Anthropic's prefill and is continued.

- A last message that calls tools begins a turn of its own; asking to continue it is refused (what
  follows calls are their results).
- The prompt (`Prompt::Chat::continue_final`, `chat::continued` in `ares-model`) is the
  conversation as the template writes it, up to the end of the last message's text: a mark of
  private-use characters goes at the end of that text, the conversation is rendered, and the
  rendering is cut at the mark. So the template lays out the turn as every turn (an empty thinking
  block before an answer without reasoning, in Qwen3.8's template) and nothing of the turn's end
  follows.
- The text is the content, or the reasoning when the content is empty and the reasoning is not:
  the reply then goes on thinking, sorted as reasoning until the closing tag.
- A template that does not write the text as given is refused.
- The reply is what comes after the given text; the given text is not repeated.

## The template of a file

`--chat-template-file <FILE>` (also a preset key) gives a Jinja chat template that replaces the
model file's for every conversation. It is compiled with the model's tokenizer at load; one that
does not compile ends the load with the file's name and the reason. The thinking tags and the call
format are read off it. It travels in `ChatOptions::template` of `ares-tokenizer`, so the models'
code does not change for it.

## Control tokens from outside the template

In a conversation only the template writes control tokens and the markers the template itself
writes. Before rendering, every spelling of one of those guarded tokens in text from outside
(content of system, user, tool and developer messages, names, tool names, descriptions and
schemas, tool result ids and string values of `chat_template_kwargs`) gets a break character: a
private-use character that occurs nowhere in the request or in the chat template. A request that
holds every candidate is refused. A break goes before the last character of a spelling and at
the edges through which a trimmed core could join a token; trimming uses the template's own
white space. After rendering the breaks are removed, and each place where one stood keeps any
guarded token spanning it plain, including tokens joined through trimming, neighbouring strings
or template text. The prompt's text is the sent text letter for letter. A template's
`startswith` and `endswith` read the text without the breaks; everything else keeps them.

The guarded tokens of a template are its control and unknown tokens, its beginning and end tokens
when they are user-defined, and the user-defined tokens whose text occurs in its source that hold
more than white space, letters and digits. The other user-defined tokens stay tokens as before,
because a template that does not write them has no markers of theirs to keep apart. Each template
carries its own set. The rule covers markers that the template's source holds whole.

The assistant's own history is broken too, except, in its text and reasoning, every guarded
user-defined token and the control tokens that are tags of its format (`history_tags`; none in a
format of channels). The text of a reply holds these tokens, so they were tokens when the model
wrote them. A spelling of any other guarded token was generated as plain tokens, and reading it
so also matches the prompt cache. Tool calls in the history are written by the template from
their parts: their names and arguments are outside text and broken too. A raw `/v1/completions`
prompt keeps the old reading, because the client wrote its markers. Images, boundaries,
`continue_final` and the token counts of `/tokenize` conversations and `input_tokens` use the
same path.

The rule covers templates that write outside text whole or trimmed. The `tojson` filter writes a
private-use character as itself, not as a `\uXXXX` escape, also with `ensure_ascii`.

## A conversation that continues from the cache

The prefix cache continues a conversation at the end of the last reply only if the next prompt,
rendered from what the client sends back, begins with the old prompt and the tokens the model
generated. That is why reasoning must come back: Qwen3.8's template writes `<think>\n`, the
reasoning, `\n</think>\n\n` and the content for an assistant message; without
`reasoning_content` it writes an empty block where the model had begun to think, so the new
prompt parts from the cached sequence at the old prompt's last token (`<think>\n` and the next
newline are one token, `<think>\n\n`).

So the server does not reshape what it returns: the reasoning is the text between the tags
without the template's own layout, the content is the rest, both exactly as generated, and the
template writes the turn back as the model generated it.

A client that sends back only `content` reads the cached whole pages before the old prompt's last
token and computes the rest again (up to a page), replaying rows between the last checkpoint and
the cached cells when they do not meet. A resume point at the end of the prompt would shrink that
for such clients; it is not built.

<details><summary>What parts a conversation from the cache (tests)</summary>

`reasoning/templates.rs` in `ares-server` plays this through the real templates and vocabularies
of Qwen3.8-27B and Qwen3.8-Flash-Next (their templates behave the same) and counts the sequence's
tokens the next prompt does not repeat:

- **None:** a reply with thinking (German with umlauts and emoji, code blocks, blank lines, tags
  that are only text); without thinking (the template closes an empty block); cut by the limit
  inside the answer or the thinking (also right after a full stop); four turns in a row, one with
  thinking off.
- **Where the template trims or lays out text differently from the model:** a model that thinks
  of nothing (`\n</think>` right after `<think>\n`) parts at the prompt's last token and the reply
  is computed again (two newlines are two tokens for the model, one for the tokenizer). A newline
  after the answer costs it and `<|im_end|>` (2 tokens); a newline before the reasoning, the whole
  reply; an empty line at the end of the reasoning, 6; an extra empty line or a single newline
  after the closing tag, 4; a closing tag without the newline before it, 5 (replies of 66 to 68
  tokens).
- **Tokens the model sampled that are not the tokenizer's tokens for their text:** a sampled reply
  of 1500 tokens wrote `...` and `"?` where the tokenizer makes `..."` and `?`; the next prompt
  parted there (token 1128 of 1867, so the engine cached the 1024 of whole pages before it). Greedy
  replies did not do it; `tokens_that_are_not_the_tokenizers_own...` holds the arithmetic.
- **Qwen3.5's own template** writes a turn's thinking only after the last user message,
  whatever `preserve_reasoning` says, so no reply is repeated: the new prompt parts 2 tokens before
  the old one's end (4 with thinking off).

Through the server (`tests/gpu/real_reasoning_cache.rs`, the synthetic small `qwen35` model on a GPU
with the 27B's template, greedy), a client that sends `reasoning_content` back gets, from
`Snapshot::requests` and `/metrics`:

| Conversation | Turn | Prompt | Cached | Computed | Replayed |
| --- | --- | --- | --- | --- | --- |
| Short questions, 314, 259 and 158 tokens generated | 1 | 66 | 0 | 66 | 0 |
| | 2 | 406 | 379 | 27 | 0 |
| | 3 | 691 | 664 | 27 | 0 |
| A system message first; the first two replies cut at 600 tokens | 1 | 405 | 0 | 405 | 0 |
| | 2 | 1035 | 1004 | 31 | 0 |
| | 3 | 1665 | 1634 | 31 | 0 |

The cached tokens are the prompt and the previous turn's tokens but the last, which is generated
and never computed (the end token or the token the limit cut off); computed are that token, the
line break, the new message and the start of the next reply. The same conversation with a client
that sends only `content`: turn 2 434 prompt tokens, 384 cached, 50 computed; turn 3 463, 384, 79
(a sampled run replayed 128 rows in turn 3). Qwen3.8-27B with a 28 000-token history and no
reasoning sent back computed 80 to 165 rows again each turn, first token after 0.34 to 0.55 s
against about 0.15 s continued.

</details>

## Tokens and properties

`crates/server/src/props.rs`.

**`POST /tokenize`** takes `content` (a text; the tokens the engine reads it as when it is a
`/v1/completions` prompt) or a chat request (`messages` and the chat fields; the tokens of its
prompt through the template, with the model's settings and the request's thinking and tools, as
`/v1/chat/completions/input_tokens` counts them). `with_pieces` adds each token's text: a string
where its bytes are whole characters, else the bytes (llama.cpp's shape).

**`POST /detokenize`** takes `tokens` and gives the text they write in a reply. Both routes
serve at most 1,000,000 tokens and 16 MiB of text or pieces in one request, and refuse more
with a 400.

- A control token (`<|im_end|>`) writes nothing in either, as in a reply; llama-server writes its
  text.
- A text is read one way everywhere, as a `/v1/completions` prompt: the text of a control token
  (`<|im_start|>`) is that token, as llama-server reads a completion prompt and, by default
  (`parse_special: true`, accepted), `/tokenize`. `parse_special: false` and `add_special` are
  refused by name.
- The same reading applies to logit-bias text keys and DRY's breakers, which llama.cpp reads
  without control tokens: a key `<|im_end|>` is the control token here.
- The engine answers through `Engine::tokenize` and `Engine::pieces` (`Model::encode`,
  `Model::piece`). `model` may be left out with one model.

**`GET /props`** (`?model=<id>` with several models) says what a model is, in llama.cpp's shape
where it fits, with `"loaded"`. A model that is not loaded stays unloaded and is described from its
preset and file (`load::read_described`: metadata and tokenizer, no tensor); its `context_length`
is the preset's context or else the longest the file declares. For a loaded model:

| Member | Content |
| --- | --- |
| `context_length`, `default_generation_settings.n_ctx` | the context of the load |
| `default_generation_settings.params` | what a request gets for fields it leaves out (`defaults` of `/v1/models`, with `max_tokens_limit`) |
| `chat_template` | the template in effect (`Engine::chat_template`) |
| `chat_template_caps` | tools and calls, thinking, whether `reasoning_effort` and `enable_thinking` change the prompt, whether it thinks by default |
| `reasoning` | its tags |
| `modalities` | `vision` when the model reads images (`Engine::reads_images`; unloaded: a preset that names `mmproj`), which Open WebUI reads to offer an upload; `audio` is always false |
| `build_info` | as `ares --version` |
| `ui_agent` | for llama.cpp's web UI ([Server](server.md#llamacpps-web-ui)) |

## JSON values

A JSON value in Ares is one type, `ares_api::Json`: request bodies, tool schemas and call
arguments, template variables and the template's view of them, the call grammar and its reader
(`ares_grammar::calls`, `tools/split.rs`), and bodies without a type of their own (`/props`,
`/v1/models`, `/tokenize`, token probabilities). `ares-api` has no JSON library: text and values
convert through `serde`, with `serde_json` in the server and the grammar. `serde_json::Value`
remains where the grammar engine takes a schema, and in tests, which use it as an independent
reader of the wire.

- **Integers** (`crates/api/src/json.rs`): exact from `i64::MIN` to `u64::MAX`, `Json::Int` up to
  `i64::MAX` and `Json::Uint` above, so each has one representation. Every other number is the
  nearest float (fractions, exponents, integers outside the range, `-0`). That is how `serde_json`
  reads, and it holds on every path: such an integer in a schema, an earlier call's arguments or
  `chat_template_kwargs` is the same integer in the prompt, the call grammar and the answer.
  llama.cpp's templates see integers above `i64::MAX` wrapped negative; Ares does not copy that.
- **Objects** keep the text's order (the order a template shows a tool's properties in) and hold
  a key once: a repeated key keeps its first place and its last value, as Python's `json`,
  JavaScript and `serde_json` do. A body of many keys reads in time proportional to its length.
- **Tools and calls are typed**: `ares_api::Tool` (name, description, schema: all a template
  sees) and `ares_api::ToolCall` (id, name, arguments as an object). The front end reads them
  once, an earlier call's arguments from their JSON text included.

## Tool calls

A chat request may bring `tools`. The template writes them into the prompt, and the model calls
one by writing the call into its reply in the form the template uses for earlier turns' calls.
A request holds at most 128 tools and 1 MiB of tool JSON, and tool names are checked for
duplicates in linear time; a request past either limit or with a repeated name is refused.

**The format is read off the template** (`ToolFormat::detect` in `ares-tokenizer`): it renders an
assistant message calling made-up tools with made-up arguments, takes the texts between names,
keys and values as the format's pieces, and accepts them only if they reproduce the rendered calls
exactly. Five forms are understood. The first is the one Qwen3.8-27B, Qwen3.8-Flash-Next and
the Qwen3.5 models write (llama.cpp's Qwen3-Coder format):

```text
<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
</function>
</tool_call>
```

A string value stands as it is; every other value is JSON. The template writes an empty line
between a message's text and the first call, and a line break between calls.

The second is Hermes' and Qwen2.5's, one JSON object between tags with the name first and the
arguments as an object (what the models of earlier Qwen generations and many fine-tunes write):

```text
<tool_call>
{"name": "NAME", "arguments": {"KEY": VALUE}}
</tool_call>
```

It has the same pieces without the three of an argument (`ToolFormat::json_arguments`: the
pieces of an argument are empty): `call_open` runs to the opening quote of the name, `name_close`
from its closing quote to the arguments, and `call_close` starts with the bracket that closes the
object.

The third form is Mistral's: a marker, the name, `[ARGS]` and one JSON object that ends the call
(`ToolFormat::call_close` is empty). The fourth is DeepSeek-V4.1's DSML (`ToolFormat::dsml` is
set): a block of calls, each with the name in a tag, and each argument in a tag whose `string`
attribute says whether the value is text (`string="true"`) or JSON (`string="false"`):

```text
<｜DSML｜ calls>
<｜DSML｜ invoke name="NAME">
<｜DSML｜ parameter name="KEY" string="true">VALUE</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>
```

The call's tags, the gaps between them and the attribute's two values are pieces of `DsmlFormat`.
The grammar writes a string as text and other values as JSON, as the attribute says; the live
splitter reads a block at every cut of the stream (`crates/server/src/tools/dsml.rs`), and the
form is read off the template without a model's name. The fifth is Muse Glimmer's channeled form:
each reply part is a channel behind a header of control tokens, and a call is the body of the
channel named after its tool.

A template in any other form (the arguments as a string of JSON, the name after the arguments,
several calls in one array) has no format here; a request with tools for it gets a 400 that says
so.

Hermes' own templates write no text for an assistant turn that calls tools (the turn is
`<|im_start|>assistant` and then the calls), so the probe's answer text is not in the rendering.
Detection then renders once more without the list of tools, so that the names stand only in the
calls, reads from the start of the conversation, and takes as `before_calls` the white space
before the first call. Tests read the published templates of Hermes-2-Pro, Hermes-3, Qwen2.5 and
QwQ (`crates/tokenizer/tests/templates/`, from llama.cpp's `models/templates`) and pass their
rendered calls through the splitter.

In the JSON form the call is returned once its arguments are seen to begin with a bracket: a
`"arguments": null` or a string of JSON is no call, and the whole text of it stays content (counted
as unread). White space before the closing `}` of the call and inside `call_close` is any white
space.

### The grammar of calls

The reply is held to the calls by a grammar, not trusted. `ares_grammar::calls` writes it in the
engine's Lark syntax, after llama-server's grammar for this format
(`common/parsers/qwen3-coder.cpp`):

- The name is one of the request's tools.
- The arguments are the schema's properties, each once: the required ones first in any order (in
  schema order above six, llama.cpp's limit), then the others in any order.
- A value whose schema allows no string is JSON the schema accepts (the engine's JSON compiler). A
  `$ref` is read in the tool's whole schema as the engine reads one in a whole schema: a pointer
  (`#/properties/from`, `#`) or an `$anchor` from the nearest schema around it with an `$id` (`id`
  in draft 4), or the `$id` of another schema. What the argument's references reach goes with it
  (`crates/grammar/src/references.rs`), without what is said to readers alone (`description`,
  `examples`). Each argument has its own copy, so all of a request's tools may take 16 MiB with
  their copies; past that the request is refused with a 400.
- A value that can only be a string is text up to the closing tag, or one of its `enum` or
  `const` strings. Its schema's rules still apply (`crates/grammar/src/strings.rs`): `pattern` as
  JSON Schema reads one (unanchored unless `^` or `$`, also inside a group or alternation at the
  edge; `\d` and `\w` ASCII), `format` by the expressions the JSON compiler uses for a quoted
  string (from llguidance), `minLength` and `maxLength` in characters. Each is a lexeme that holds
  no closing tag, so the value still ends at the first one.
- A value that may be a string or something else is text up to the closing tag, without the
  string's rules.
- In the form with a JSON object, the arguments are one object the engine's JSON compiler holds to
  the tool's schema as a whole: its properties in the order of the schema, the required ones
  there, and no property the schema does not name unless it says `additionalProperties` (or puts
  the schema together from others). A tool name that needs an escape in a JSON string is refused.
- A call may be followed by white space and, when several are allowed, another call; then the
  reply ends. `strict` changes nothing.
- The engine calls itself for every schema inside another, also over a reference, and refuses a
  schema after 50 000 of them ("schema too large", a 400). So a grammar is compiled on a thread of
  its own with a stack for that many (600 MiB, taken only as far as it is used: about 250 MB at
  the very most). The same holds for the schema of a `response_format`.
- Copies made by merging schemas are bounded in the patched llguidance, and a merged pattern in
  the patched derivre behind it (`vendor/llguidance/src/json`, `vendor/derivre/src/relevance.rs`,
  see their ARES.md): copied schema bytes past 100 MiB (`max_copied_bytes` beside `max_size`) or
  one `And` derivative of merged patterns past 4096 branches is refused with a 400 naming schema
  copies or schema patterns. At most two grammars compile at once in a process, also when clients
  leave: the bridge takes an async semaphore of two inside `hand_over` before its `SUBMISSIONS`
  turn, only for a request with a structure, and holds both permits in the blocking closure until
  the compile has ended and the prompt is tokenized. Comparing `patternProperties` costs the cube
  of the count in each object; one schema may spend 32 << 20 over all its objects (`check_disjoint`
  refuses more before comparing any pair), and the sum over the tools of one request is not
  bounded by that check. An object with more than 21,845 required members is refused before
  ordering them. A refused tool's message names the tool as
  the client wrote it, keeps the engine's reason and is at most 500 characters. Tools' Lark rules
  are built on a blocking thread (`CallRule::lark` takes tens of milliseconds for 300 tools).
- The engine numbers the symbols of a grammar with 16 bits and panics when they are too many, which
  ends a server built for release. So Ares builds the grammar first, counts them as the engine
  will, and refuses a grammar of 65 525 or more with a 400. This holds for a grammar of any kind.
- For a GBNF grammar the engine calls itself for the rule that a rule names and for a group inside
  another, and has no limit of its own. Ares refuses more than 100 000 of them together (each rule
  counts one, and the groups inside each other in it).
- The schema of a tool or an argument may set the engine's own options (`x-guidance`). The engine
  tells 256 kinds of white space apart and panics at one more, so the tools of one request may have
  200 different `x-guidance` options; more are refused with a 400.
- A rule that makes no sense (`minLength` above `maxLength`; a pattern that is no regular
  expression, has an anchor away from its edges or a word boundary) refuses the request with a
  400. An unknown `format` is left out, as llama-server does.

| `tool_choice` | The reply |
| --- | --- |
| `auto` (default) | free until the model writes `<tool_call>` (the rule's trigger), in the answer or inside its thinking; from there calls, and nothing after them |
| `required` | calls from the answer's first token (after the template's empty line), or from `<tool_call>` inside the thinking; at least one |
| a named function | as `required`, and every call is of that function; the prompt still lists all tools |
| `none` | text: tools are in the prompt, no rule binds, and a call the model writes stays in `content` (as llama-server) |

A channeled chat template (Muse Glimmer's: each reply part is a channel behind a header of control
tokens, `<|start|>assistant to=self<|message|>...<|eom|>`) binds no rule in any row: a grammar
cannot match a control token, and a rule that began after the first `<|eom|>` would bind inside
whatever channel comes next. `auto` and `none` are served (with `auto` the splitters read the
calls the model writes, unconstrained: a call that does not parse stays in `content`),
`required`, a named function and structured output beside tools are refused with a 400 saying so,
and so is `response_format`, `json_schema` or `grammar` alone. This holds with
`reasoning_format: none` too, for the channels belong to the template, not to the reasoning
format.

`parallel_tool_calls: false` allows one call. A thinking model's reasoning is free in every case;
the rule (or the wait for the trigger) starts after its closing tag, or at a call it opens before.
With `required` or a named function the end tokens are banned while the reply thinks, so it cannot
end as reasoning alone: it ends with a call or at the limit.

**Cost** (`mask_cost` of `ares-grammar`, the Qwen3.5 family's 248,320 tokens, one core under load): a tool's
grammar compiles in about a millisecond. A step's mask along random walks takes a median of 2 µs
inside a string argument (3 µs at the 90th percentile, 1.8 ms at most) and 3 µs inside JSON
arguments (5 µs, 53 µs at most).

### A call inside the thinking

These models sometimes write `<tool_call>` while still thinking, without `</think>`. When tools may
be called (`auto`, `required`, a named function) the marker ends the reasoning where it stands, as
llama-server does for these templates (`thinking_end_tags` in llama.cpp's `common/chat.cpp`). The
marker is the detected `ToolFormat`'s trigger and the tags are the detected thinking's.

- **The engine.** The request's structure names the marker as an interrupt
  ([Structured output](structured-output.md#a-text-that-ends-the-reasoning)) with the call rule.
  From the token after the marker the reply is held as a call after `</think>` is.
- **The reply.** The reasoning splitter ends at the marker (`Splitter::ends_at`, set by
  `Sorter::new` when the request has a call splitter) and passes the marker on as the content's
  first text, where `CallSplitter` reads the call. `reasoning_content` is the text before the
  marker without the white space between (llama-server leaves it in); `content` is empty; no part
  of the marker reaches either, however a stream cuts the text. White space at the end of the
  reasoning is held back one piece, until the next shows whether the marker follows. A raw reply
  (`reasoning_format: none`) keeps the thinking in `content` and has the call too.
- **The next turn.** `</think>` cannot follow such a call (the rule allows white space, another
  call, the end). When the turn comes back the template writes `<think>`, the reasoning,
  `</think>`, an empty line and the call: the same prompt as for a reply that closed its thinking
  (`tools/templates.rs` with the synthetic `qwen35`'s, the 27B's, Flash-Next's and Qwen4's
  templates). The cached sequence
  is repeated up to the end of the reasoning and the call is computed again (41 of 56 generated
  tokens in the test).
- **`tool_choice: none` or no tools.** Nothing binds and nothing reads calls: the marker is
  reasoning text. llama-server ends the reasoning there too and returns the rest of the thinking as
  `content`.

### The calls in the reply

`CallSplitter` reads the calls out of the content as it comes. It holds back what may still be
markup, so a stream's pieces are the same however tokens cut the text and no markup reaches
`content`. The white space between content and a call, and after the last call, is the template's
layout and belongs to neither.

- A call comes back in `tool_calls` with an id (`call_`, the request id and the call's index), the
  name and the arguments as one JSON object's text, as llama-server writes it
  (`{"city":"Köln","days":3}`): a string of the format as a JSON string, any other value as the
  JSON the model wrote, and a value that may be either as JSON if it is JSON of a kind the schema
  allows, else a string.
- A stream sends OpenAI's deltas: one with index, id, type and name, then argument fragments.
- `content` of a reply that is only calls is the empty text, as llama-server writes it.
- `finish_reason` is `tool_calls` when the reply ended by itself (or at a stop string) and has a
  call.
- Assistant messages with `tool_calls` and `tool` messages are checked (a name; arguments that are
  a JSON object) and handed to the template.
- **Cut by the limit:** the reply ends with `length` and returns the call as far as it came: the
  name if whole, arguments that are not whole JSON (`{"city":"Köl`). A call whose name was cut is
  not returned. llama-server and OpenAI do the same. A stop string that cuts a call gives the same
  call with `tool_calls` as the reason, as llama-server does.

**A namespace the model made up.** Where no rule binds the name (a channeled template), it is what the
model wrote. Muse Glimmer's template shows it calls of
`example_tool_name_1.example_function_name_1`, and it makes a namespace up for tools that have
none: in about one of six first calls of a conversation (`bash.bash`, sometimes `bash.exec`),
and in most calls after a client has refused one and sent the name back in the history.
`CallSplitter::offered` settles the name, for every API, before the call goes out:

1. a name of a tool of the request stays, with or without a dot, also where the part behind its
   dot is another tool;
2. else, when what stands before the first dot is the name of a tool, the call is that tool's, if
   the name is `NAME.NAME` or no tool of the request begins with `NAME.` (as in vLLM's
   `vllm/tool_parsers/muse_tool_parser.py`);
3. else, when the name is `functions.` and the name of a tool, the call is that tool's, if no tool
   of the request begins with `functions.`. This step is Ares's own. No other namespace gives way to
   what stands behind it: `github.delete` need not be the tool `delete`, nor `todo.write` the tool
   `write`;
4. any other name goes on as it is.

The tool found gives the schema the arguments are typed by. The rule is no option and asks for no
template: where the grammar binds the name, it is always a tool's. The next turn is rendered with
the name found, so the prompt cache matches only up to the name the model wrote, and the rest of
that call is read again, once.

**A call that drifted from the format** (row T05 of the
[feature checklist](../studies/feature-checklist.md); `tools/recover.rs`). Where no rule binds (with
`auto`, before the marker) a model may skip the marker and write `<function=NAME>` and its
arguments at once, as Qwen's models now and then do; llama-server takes that as a call.
`CallSplitter` reads it back as a call when the name is one of the request's tools and the rest is
that tool's call apart from slips:

- the format's white space and the marker's closing tag may be missing, and the reply's end may
  cut the tags closing the last value and the call;
- each argument is a schema property, once, all required ones present, typed as in a call in the
  format;
- a value that cannot be a string is JSON after repairs: a comma before a closing bracket, single
  quotes, Python's `True`, `False`, `None`, brackets the end left open.

Anything else stays text, byte for byte. Such text is held back from its opener until decided and
goes out whole, as a call (arguments in one fragment) or as content. It is decided as soon as it
can be no call (an opener in prose followed by words goes out at once). With
`parallel_tool_calls: false` the first call is the one; a later drifted or marked call is content.
The drifted form's pieces are the format's own without white space (`Drift::of`).

**A JSON call without its marker** (the form with one JSON object, `JsonDrift` in `tools/recover.rs`).
A model whose template writes `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` now and
then writes the object alone, bare or in a code fence. Where no rule binds, `CallSplitter` holds the
text from a brace that opens an object whose first key is the name's and whose name is a tool of the
request, and reads it back when the reply begins with it (white space and the code fence apart) and
everything from there to the end of the reply is calls:

- nothing but white space and the fence comes before the first object. A reply that explains first
  ("Here is the format:" and an object) may be showing what a call looks like, and a call the
  client then runs would be a wrong one; it stays text (`led` in `CallSplitter`). The price: a model
  that announces its call in a sentence and drifts is not read back;
- each object has exactly the two keys of the format (any spacing), a tool of the request, and
  arguments that are an object of that tool's schema (keys of its properties, once, the required
  ones all there, each value of a kind the schema allows, one of the `enum`, equal to the `const`,
  within `minimum`/`maximum` and `minLength`/`maxLength`: `ares_grammar::calls::admits`; `pattern`,
  `format`, the items of arrays and the properties of nested objects are not looked at; no repairs);
- between the objects and after the last only white space stands, and the fence that closes the one
  they were opened in. An example inside an explanation, an object with text after it, a fence
  that is not closed, an unknown tool or an object the end cut all stay text, byte for byte, and
  count as unread (`ares_unread_tool_calls_total`).
- With `parallel_tool_calls: false` several objects in a row are text.

The text is held from the brace until decided (calls come out whole when the reply ends; text as
soon as it can be no call), so a streamed call's arguments come in one fragment. Text that is
no call goes out up to its brace, and the rest is read again: it may hold the marker of a call.

### Drafts under the tools' rule

The text with drafts is the text without. A request with tools that may be called has a rule:

- With `auto` the rule is free for the thinking and the text before a call: the request takes the
  model's drafts like one without tools, and the conductor stops taking a window's tokens at the
  one that makes the rule bind (the trigger, also inside the thinking; see
  [Structured output](structured-output.md#drafts)). Inside a call it takes the n-gram drafter's
  drafts alone.
- With `required` or a named function the thinking rows ban the end tokens without a mask and are
  free for the model's drafts as well (#142): the request takes the chain's drafts while it thinks,
  up to the token that ends the thinking (the closing tag or the marker of a call), and inside the
  call the n-gram drafter's alone.

Host tests on the synthetic model: `crates/runtime/tests/tools.rs` (under the rule) and
`crates/server/tests/tools_engine.rs` (request to answer, whole and streamed the same), each with a
call after the thinking and one inside it.

### Where this differs from llama-server

| | llama-server | Ares |
| --- | --- | --- |
| `required` | text may come before the first call | the answer is a call from its first token |
| a named function | read as `auto` (it reads `tool_choice` as a string) | enforced |
| `response_format` or `json_schema` beside tools | wins silently | refused (`grammar` is refused by both); with `tool_choice: none` the other rule applies and tools are only in the prompt |
| `<tool_call>` inside the thinking | ends the thinking with or without tools | only when tools may be called |
| `enum` strings | any text accepted | enforced |
| white space between content or reasoning and a call | part of them | part of neither |

The legacy `functions` and `function_call` are refused.

<details><summary>Tests with real models</summary>

`crates/server/tests/gpu/real_tools.rs` (the synthetic small model on one card, the 27B on two, or a
real model named by `ARES_TEST_API_MODEL`). Whether a model opens a call inside its thinking is
the model's business, so that test forces it: it bans the token of `</think>` with `logit_bias`
and biases the marker's token by the least step of a ladder with which the reply has a call, with
tools that take no free-text argument (a string could hold the marker). Under the ban alone the
synthetic model writes one letter on to the limit and never writes the marker. With a bias of 6
(8 sampled) a real model opens the call inside its thinking, and the call comes back with the reasoning
before it, the same raw, streamed and without drafts. The ladder's last step is more than two
logits apart, so a model that follows no smaller one has the marker as its first token.

</details>

## The Messages API

`POST /v1/messages` is Anthropic's Messages API (`anthropic.rs`, `anthropic/`). The reply comes back
as a message with content blocks, or as Anthropic's events.

| Field | Here |
| --- | --- |
| `model` (missing: the one model served), `max_tokens` (required), `temperature`, `top_p`, `top_k`, `stream` | as on the chat route |
| `system` | a string or text blocks: one system message |
| `messages` | turns of `user`, `assistant` and `system`, a string or blocks. User: `text`, `image` (a `base64` source with an `image/` media type; read with `--mmproj`), `document` (a text file or PDF, [Server](server.md#documents)), `tool_result` (a string, or text and image blocks; becomes a `tool` message where it stands). Assistant: `text`, `thinking`, `redacted_thinking`, `tool_use`. System: text; before every other turn it joins the system prompt, after one it becomes a user turn |
| `tools` | `name`, `description`, `input_schema`; `type: custom`, `strict`, `eager_input_streaming` ask for what is always done |
| `tool_choice` | `auto`, `any` (the chat route's `required`), `tool` with a name, `none`; `disable_parallel_tool_use` allows one call |
| `thinking` | `enabled` and `adaptive` switch thinking on, `disabled` off; absent: `--reasoning` decides. `budget_tokens` is the chat route's `reasoning_budget_tokens`. `display: "omitted"`: below; `summarized` and `updates` give the thinking whole |
| `stop_sequences` | the stop strings |
| `output_config` | `format` with a JSON schema is `response_format`; `effort` is `reasoning_effort`, except `high` (Anthropic's default), which is the template's default |
| `context_management` | the edits `clear_thinking_20251015` and `clear_tool_uses_20250919`, and `applied_edits` in the response (below) |
| `metadata`, `service_tier` | accepted, without effect |
| `cache_control` | accepted on the body, blocks and tools, without effect (below) |

The text blocks of one message are joined by a line break. A result with `is_error` gets `Error: `
before its text (the template has no other place for it). `x-api-key` is one of the two key
headers ([Server](server.md#who-may-use-the-server)). `anthropic-version` and `anthropic-beta` are
not read: there is one version, and a beta's field is served or refused by name.

**Refused** with a 400 that names it, in Anthropic's error shape (`{"type": "error", "error":
{"type", "message"}}`, with the chat route's status): an image or document outside a user turn (an
image may also stand in a tool result), an image or document at a URL, tools of a type Anthropic's
service defines or runs (`web_search_...`, `bash_...`) and the blocks they leave in a history,
`defer_loading`, `mcp_servers`, `container`, other `context_management` edits (compaction),
citations, and any unknown member.

**Thinking and signatures.**

- At Anthropic `budget_tokens` is a target the model may overshoot; here it is a bound (as vLLM
  maps it). `max_tokens` bounds thinking and answer together, as at Anthropic.
- A thinking block carries the fixed signature `unsigned`: the server has no secret, and an empty
  signature may make a client drop the block. A returned thinking block is its message's reasoning
  whatever its signature. A reply's blocks sent back unchanged are the turn the chat route gets
  back with `reasoning_content`, so the prefix cache continues
  ([above](#a-conversation-that-continues-from-the-cache)).
- `redacted_thinking` is accepted; nothing of it enters the prompt.
- **`display: "omitted"`.** As Anthropic does, thinking blocks have an empty `thinking` and a
  signature that carries it, so a client that sends the block back continues the conversation. The
  signature is `ares-reasoning:` and the reasoning in base64. A returned block with an empty text
  and such a signature is its turn's reasoning (a text that is there wins; a broken carried
  signature is refused). A stream has no `thinking_delta`: the block opens empty and its
  `signature_delta` carries all of it. `summarized` gets the thinking whole: there is no summary.

**Cache markers.** The server caches every prefix by itself, so `cache_control` changes nothing and
its `ttl` is no promise. The usage has `cache_read_input_tokens` (from the cache), `input_tokens`
(the rest; the two add up to the prompt, as at Anthropic) and `cache_creation_input_tokens`, 0.

**Why a reply ended.** `end_turn`, `max_tokens`, `tool_use`, or `stop_sequence` with the string in
`stop_sequence` (in the message and in a stream's `message_delta`). A reply with calls ended to
call them, also when a stop string cut it.

**Context edits** (`anthropic::edits`). Read with the body, applied to the chat request once its
model is known, because a trigger counts prompt tokens.

- `clear_thinking_20251015` removes the thinking from assistant turns before the last
  `keep.value` turns. A turn begins with a user message that is not only tool results; the turn in
  progress and turns without thinking count. No `keep` keeps one; `"all"` keeps all. It runs first
  among several edits, as at Anthropic.
- `clear_tool_uses_20250919` replaces the results of the oldest calls, their images too, with
  `[tool result cleared to save context]` once the prompt passes `trigger` (`input_tokens`, 100 000
  by default, or `tool_uses`), except the last `keep.value` calls (3) and the tools in
  `exclude_tools`. `clear_tool_inputs` sets their arguments to `{}`. It does nothing when it would
  remove fewer than `clear_at_least` tokens. Anthropic does not publish its placeholder; this one
  is Ares' own. It may be given once.
- The response lists what changed the prompt in `context_management.applied_edits`
  (`cleared_thinking_turns` or `cleared_tool_uses`, and `cleared_input_tokens`), in the message
  and a stream's last `message_delta`; an empty list when nothing did; no member without edits.
  `/v1/messages/count_tokens` adds `context_management.original_input_tokens`.
- The counts come from rendering and tokenizing before and after an edit that changes the prompt
  (no device); a count copies only the prompt, and the prompt is copied to be put back only for
  `clear_at_least`. Finding what to clear takes one pass over the conversation, not one for each
  call (#398). A cleared result mid-conversation parts the prompt from the cached one there, as at
  Anthropic; checkpoints at message boundaries limit the cost to the rows after it.

**Claude Code.** Every request of Claude Code 2.1.301 has `context_management` with
`clear_thinking_20251015` and `keep: "all"`, `thinking: {"type": "adaptive", "display":
"updates"}`, `output_config: {"effort": "high"}`, and `system` turns inside its messages (its
environment after the first question; `<total_tokens>N tokens left</total_tokens>` after tool
results).

- Qwen3.8's templates take a system message only first, so a later system turn becomes a user
  turn with its text (`generate::place_system_messages`, the rule of every route).
- Flash-Next's template knows `xhigh` (its default), `medium` and `low`, so `high` is the
  template's default.
- `display: "updates"` asks for progress notes between calls, which the server does not have; the
  thinking comes back whole, which also writes it into the next prompt as generated.
- **The billing line.** Claude Code begins its system prompt with
  `x-anthropic-billing-header: ...; cch=a5145;`, whose `cch` changes every request and would part
  every prompt from the cache at its first line. The five bytes after `cch=` become `fffff` when a
  `;` follows them, in a string system prompt and every text block of one, exactly as llama-server
  does (its PR 21793). Nothing else of a prompt changes.

**The stream.** `message_start`; per block `content_block_start`, its deltas (`thinking_delta`,
`text_delta`, `input_json_delta`; a thinking block gets a `signature_delta` before it closes) and
`content_block_stop`; then `message_delta` with the reason and usage, and `message_stop`.

- Blocks come in the order the model wrote them, numbered from 0. A whole message is the same
  events put together, so the two cannot differ.
- The engine counts the prompt at the end, so `message_start` has zero usage and `message_delta`
  all of it. `ping` while the engine is silent.
- The response starts when the engine has produced its first step, so a request the engine refuses
  gets an HTTP status, or after `Config::stream_wait` (10 s) without one (`Generation::first`, on
  all three streaming APIs). A response that does not start makes Claude Code give up and resend:
  it did so after six minutes while Flash-Next read its first prompt of 16 000 tokens.
- A failure after the stream began is an `error` event, and the stream ends without
  `message_stop`.
- A `tool_use` block's input is the JSON text the model wrote, byte for byte; a call `max_tokens`
  cut has its fragments in a stream and `{}` in a whole message. Call ids are `toolu_`, the request
  id and the call's index.

**`POST /v1/messages/count_tokens`** reads a body as `/v1/messages` does (`max_tokens` may be left
out) and returns `{"input_tokens": N}`, generating nothing. `Engine::count_tokens` renders and
tokenizes with the model's own encoding, so the count is what a run of the request reports
(computed plus cached), which a host test checks through the real runtime. An engine that cannot
count answers 501.

**Where llama-server differs:** it concatenates system blocks with nothing between them, moves a
user turn's text before its tool results, reads `tool_choice` `tool` as `any` and ignores `none`,
drops `thinking: disabled`, `is_error`, `disable_parallel_tool_use` and every unknown member,
passes images on, enforces `budget_tokens` in its sampler, and answers `end_turn` for a stop string
(naming it in `stop_sequence`); here it is `stop_sequence`, as at Anthropic.

Tests on the synthetic small model: `crates/server/tests/gpu/real_messages.rs`; real models run
through `ARES_TEST_API_MODEL` (the 27B on one card, or Flash-Next or Qwen4 35B-A3B).

## The Responses API

`POST /v1/responses` is OpenAI's Responses API without state (`responses.rs`, `responses/`). The
reply comes back as a response object with output items, or as the API's typed events.

| Field | Here |
| --- | --- |
| `model`, `temperature`, `top_p`, `stream` | as on the chat route |
| `instructions` | a system message |
| `input` | a string (one user message), or items: messages (`user`, `assistant`, `system`, `developer`; a string or `input_text`/`output_text` parts; in a user message `input_image` with a data URL, `detail` accepted, and `input_file` with a text file or PDF), `function_call`, `function_call_output` (a string or `input_text` parts), `reasoning` |
| `tools` | functions: `type: "function"`, `name`, `description`, `parameters`, `strict` (arguments follow the schema either way) |
| `tool_choice` | `auto`, `none`, `required`, `{"type": "function", "name"}` |
| `parallel_tool_calls` | as on the chat route |
| `max_output_tokens` | the token limit; a cut reply has status `incomplete` and `incomplete_details.reason: "max_output_tokens"` |
| `reasoning` | `effort` is `reasoning_effort` (`none` switches thinking off); `summary: "auto"` is accepted and no summary is written |
| `text.format` | `text`, `json_object`, `json_schema`: the chat route's `response_format` |
| `include` | `reasoning.encrypted_content` accepted, adds nothing (below) |
| `truncation` | `disabled` (default) or `auto` (below) |
| `store`, `background` | `false` (below) |
| `metadata`, `user`, `safety_identifier`, `service_tier`, `client_metadata` | accepted, without effect; `metadata` and `user` are said back |
| `prompt_cache_key`, `prompt_cache_retention`, `prompt_cache_options` | accepted, without effect: the server caches every prefix itself and drops by its own budget |

**Messages.** The parts of one message are concatenated. The items one reply returned for a turn
(reasoning, message, calls) become one assistant message again; an item that does not continue a
turn in that order begins another. `instructions` and `system`/`developer` messages before the
conversation are one system message, joined by an empty line (Codex puts its instructions at the
head of `input`). A later one becomes a user message with its text, for a template that takes a
system message only first (`ChatFormat::system_first`; `generate::prepare`,
`place_system_messages`); a template that takes one anywhere gets it where the client put it.

**Refused** with a 400 that names it, in OpenAI's error shape: `input_audio`; an `input_file` or
`input_image` by `file_id` or `file_url` (no files are kept, nothing is fetched); an
`input_image` outside a user message; tools that are not functions (`web_search`, `file_search`,
`code_interpreter`, `computer_use`, `mcp`, `local_shell`, `custom` and the like), the items they
leave in a history, and a `tool_choice` naming one or a subset (`allowed_tools`); `prompt`
templates; `top_logprobs` and `include: ["message.output_text.logprobs"]` (a reply's tokens are
not told apart by answer, reasoning and calls); `text.verbosity`; `reasoning.summary` `concise`
and `detailed`; `max_tool_calls`; `stream_options.include_obfuscation: true`; any unknown member.
Only this API's members are read: the chat route's sampler fields (`top_k`, `min_p`, `seed`,
`stop`, ...) are refused, as on Messages.

- **No state** (decision 20 of the feature checklist), as llama-server, ollama and Strata. A
  response says `"store": false` even when the request left `store` out (OpenAI's default is
  `true`). `store: true` is refused. Codex sends `store: false` with every request
  (`codex-rs/core/src/client.rs`); the OpenAI SDKs send it only when set.
  `previous_response_id`, `conversation`, `background: true`, an `item_reference` and a `prompt`
  template are refused by name. `GET` and `DELETE /v1/responses/{id}`, `cancel`, `input_items` and
  `compact` answer 404 saying no response is kept. Stored responses (row A05) are not built.
- **Reasoning items.** A reply's reasoning is one `reasoning` item before the message. Its
  `content` is the reasoning as written, in a `reasoning_text` part (the API's form for visible
  reasoning); its `summary` is empty; it has no `encrypted_content` (nothing to hide, no secret).
  A returned item is its turn's reasoning: the text of its `content`, whatever its id. An item
  sent back unchanged is the turn the chat route gets back with `reasoning_content`, so the prefix
  cache continues. A returned `summary` or `encrypted_content` is accepted and nothing of it enters
  the prompt; a client that sends back only those pays what a chat client pays that drops
  `reasoning_content`: the last turn is computed again.
- **`include`.** `reasoning.encrypted_content` asks for reasoning items a stateless client can
  send back; Codex asks for it every time. Every reasoning item here is such an item, so it is
  accepted and adds nothing. Other values are refused by name.
- **`truncation`.** With `disabled`, an input that does not fit is the error
  `context_length_exceeded`. With `auto` (OpenAI: "drop input items in the middle of the
  conversation") the oldest turns leave whole until the prompt and one reply token fit. A turn is
  a user message and what follows up to the next (answer, calls, results, so no result loses its
  call). The leading system messages and the last turn stay; a conversation that does not fit with
  its last turn alone gets the error. The whole prompt is counted once; when it does not fit, the
  search for the number of turns starts at the turns that would fit if all were of a size (the
  context over the whole count), steps from there twice as far each time until a try goes the
  other way, then halves between the two (`responses::DropSearch`). A conversation just past the
  context, as an agent's is at each turn, takes a few counts; one of which little fits starts near
  its end. Each try counts only the turns it keeps, and copies only those (#399). The cut parts
  the prompt from a cached one at its first turn.
- **The usage.** `input_tokens` is the whole prompt, `input_tokens_details.cached_tokens` the part
  from the prefix cache, `output_tokens` what was generated, and
  `output_tokens_details.reasoning_tokens` the thinking. The response has the chat route's `timings`
  beside the usage.
- **`output_text`** is not sent. The official SDKs assemble it from the items; llama-server does not
  send it either.
- **Said back:** `instructions`, `max_output_tokens`, `temperature`, `top_p`, `tools`,
  `tool_choice`, `parallel_tool_calls`, `text`, `reasoning`, `metadata` and `user` as given (`null`
  where not given, except the model defaults named above), the `truncation` asked for (`disabled`
  without one), `store: false`, `background: false`, `previous_response_id: null`. They are said
  back in `response.created`, `response.in_progress` and the response at the end, not in the
  reports of progress, which come once a step of the prompt and name only the response; and
  `metadata` is held to OpenAI's limits (16 pairs, keys of 64 characters, string values of 512).
  The reply's size does not grow with the request's beyond that (#400).

**Truncation and context shift elsewhere** (F18 of the feature checklist). A cut of a prompt to its
last tokens is not built, and context shift is not possible:

- llama.cpp's server no longer cuts a prompt that is too long ("exceeds the available context
  size"). Its context shift (`--context-shift`, off by default, `n_keep`, `n_discard`) drops tokens
  from a running sequence's K/V; it is off for any model whose memory cannot shift
  (`llama_memory_can_shift`), which is every model with recurrent state. A delta-rule state holds
  every token it has read, so both of Ares' models are such models. A generation that reaches the
  context's end ends with `length`, as in llama.cpp.
- vLLM's `truncate_prompt_tokens`, TGI's `truncate` and SGLang's `--allow-auto-truncate` cut a
  prompt to its last tokens. In a rendered conversation such a cut lands anywhere, the system
  prompt included. A conversation is cut by whole turns: `truncation: "auto"` here, or the
  client's own choice. The refusal of such a field says so.

**Output.** In the order the model wrote it: the reasoning item, the message (one `output_text`
part), then one `function_call` item per call with `call_id` (`call_`, request id, index), `name`
and `arguments` as the JSON text the model wrote. Item ids are `rs_`, `msg_` or `fc_`, the request
id and the output index. An item the limit cut has status `incomplete`; a cut call has its
arguments as far as they came.

**The stream.** `response.created`, `response.in_progress`, then per item
`response.output_item.added`, its events and `response.output_item.done`, then
`response.completed` or `response.incomplete` with the whole response. Every event has a
`sequence_number` from 0.

- A reasoning item and a message: `response.content_part.added`, deltas
  (`response.reasoning_text.delta`, `response.output_text.delta`), the text again
  (`response.reasoning_text.done`, `response.output_text.done`), `response.content_part.done`.
- A call: `response.function_call_arguments.delta` and `.done`.
- Stream and whole response come from the same `Output` (`responses/reply.rs`), so they cannot
  differ. The usage is in the last event only. A failure after the stream began is an `error`
  event (`code`, `message`, `param`) that ends it. There is no `[DONE]`.

**Counting.** `POST /v1/responses/input_tokens` reads a Responses body and
`POST /v1/chat/completions/input_tokens` a chat body; both return `{"object":
"response.input_tokens", "input_tokens": N}` (OpenAI's and llama-server's shape) and generate
nothing, through `Engine::count_tokens` as for Messages.

**Where llama-server differs:** it silently drops tools that are not functions, `store`,
`background`, `truncation`, `include`, `text` and every unknown member, passes the chat route's
fields through, and reads a `tool_choice` naming a function as `auto`; here each is served or
refused. It requires a reasoning item to have a `summary` and a non-empty `content`, and writes
`encrypted_content: ""`. Its stream has no `sequence_number`, no `response.reasoning_text.done`,
no `response.function_call_arguments.done` and no part events for reasoning, numbers items by the
kinds it has seen, and calls every response `completed`, even one the limit cut.

**Not built:** a switch that turns thinking on for a template whose default is off and that does
not read `reasoning_effort` (the route has `effort` alone; `--reasoning` decides for the server);
token probabilities; custom tools (free-text input); `text.format` beside tools that may be called
(one rule per reply). What Codex sends was read in its source, not tried against a running Codex.
Tests on the synthetic small model: `crates/server/tests/gpu/real_responses.rs`; real models run
through `ARES_TEST_API_MODEL` (the 27B on one card, or Flash-Next or Qwen4 35B-A3B).

## Images

Both models read images through a projector (`--mmproj`, see [Images](images.md)): an `image_url`
part with a data URL on chat, an `image` block on Messages, an `input_image` part on Responses.
Remote URLs are not fetched.
