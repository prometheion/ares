# HTTP API

Ares speaks the OpenAI chat, completion and Responses APIs, Anthropic's Messages
API, and llama.cpp's `/props`, `/tokenize` and `/detokenize`. A request is served
in full or refused: a field the server does not serve is a 400 that names it,
never dropped, inside a message, a part, a tool or `stream_options` too.
`null` counts as "not set".

## Routes

| Method | Path | What it is |
| --- | --- | --- |
| `GET` | `/health` | `{"status": "ok"}`, or 503 [while the model loads](#while-the-model-loads); open without a key |
| `GET` | `/v1/models` | every model: id, aliases, status, the defaults of its requests |
| `POST` | `/v1/chat/completions` | OpenAI chat, whole or streamed |
| `POST` | `/v1/completions` | OpenAI completion of a text prompt, whole or streamed |
| `POST` | `/v1/messages` | Anthropic Messages, whole or streamed |
| `POST` | `/v1/responses` | OpenAI Responses, without state |
| `POST` | `/v1/chat/completions/input_tokens`, `/v1/messages/count_tokens`, `/v1/responses/input_tokens` | count the prompt of a request of that API; nothing is generated |
| `POST` | `/v1/chat/completions/control` | llama.cpp's control of a running completion: `{"id", "action": "reasoning_end", "model"}` ends its thinking ([Thinking](#thinking)) |
| any | `/v1/responses/{id}`, `/v1/responses/{id}/{what}` | 404: no response is kept |
| `GET` | `/props` | what a model is (llama.cpp's shape); `?model=<id>` with several models, without it the server's own |
| `GET`, `POST` | `/lora-adapters` | the LoRA adapters of a model and their global scales; `POST` sets the scales (`?model=<id>` with several models) |
| `GET` | `/slots` | the sequences of a model that run at once: `id`, `n_ctx`, `is_processing`; `?model=<id>` with several models |
| `GET`, `POST` | `/tools` | the tools the server runs itself, none: `[]`, and a 403 for a call |
| `GET`, `DELETE` | `/v1/stream?conv_id=<id>&from=<byte>` | a streamed chat that went on after its connection: read again from a byte, or stopped ([llama.cpp's web UI](#llamacpps-web-ui)) |
| `POST` | `/v1/streams/lookup` | `{"conversation_ids": [...]}`: the streams of those conversations |
| `POST` | `/tokenize`, `/detokenize` | text to tokens and back (llama.cpp's shapes) |
| `GET` | `/metrics` | counters and histograms in the Prometheus text format; `?model=<id>` with several models |
| `POST` | `/models/load`, `/models/unload` | `{"model": "<id>"}`: load or unload a model; answers `{"success": true}` at once |
| `GET` | `/models/sse` | Server-Sent Events: the state of every model, then every change (`{"model", "event": "model_status", "data": {"status", "reason", "load"}}`; while a model loads its `load` (`phase`, `bytes_done`, `bytes_total`, `elapsed_seconds`, `doing`, `first_start`) comes again every two seconds) |
| `POST` | `/v1/systemone` | decisions (Jev mode): questions about a state answered by choosing among options, see [Decisions](#decisions) |

Every request that needs a model names it in `model`: an id or an alias. One rule
holds on every route (chat, completions, Responses, Messages, `count_tokens` and
`input_tokens`, decisions, `/tokenize`, `/detokenize`, and `/props`, `/slots` and `/metrics`
with `?model=<id>`):

- **One model served** (a preset file with one model is one): a request without `model`, with
  an empty one, or with a name no model has is that model. Clients that never send a name, such
  as the llama.cpp web UI against a single model, work as they are, and so do harnesses that
  call the model by a name of their own: the answer says the model's id. `/models/load` and
  `/models/unload` are by name: a name no model has is a 404 there.
- **Several models served:** a request without a name is a 400 (`invalid_request`, param
  `model`) that lists the ids to choose from (the decisions route answers in its own error
  shape, a 422 with `detail`).
- **A name no model has**, with several models served, is a 404 `model_not_found` that lists
  the ids.

A model that is not loaded is loaded, and the request waits; with a preset file the model idle
the longest makes room, and a model that serves requests is never unloaded under them.
`/tokenize` and `/detokenize` without a name use the one model if it is loaded (503
`model_not_loaded` if not); with a name they load it. A path the server does not have is a 404
`not_found`, written to the log at debug level only (the stored-response routes under `/v1/responses/{id}`
refuse with the same code and are logged as refusals, a warning).

| Status | When |
| --- | --- |
| 400 | a field the server does not serve, a wrong value, a prompt longer than the context (`context_length_exceeded`), an image without `--mmproj` |
| 401 | a key is missing or wrong (with `WWW-Authenticate: Bearer`, except on `/v1/messages`) |
| 403 | a `Host` or a web page's `Origin` the server does not answer to (see [Keys and access](#keys-and-access)) |
| 404 / 405 | an unknown route, or a model no model has (with several models served) / a wrong method |
| 408 / 413 | the body did not arrive within `--timeout` / the body is larger than 64 MiB |
| 503 | `overloaded` with `Retry-After: 1` (the `--queue` is full), `model_load_failed`, `model_not_loaded` (`/tokenize` and `/detokenize` without a `model`, when the model is not loaded), the server is stopping, `restarting` with `Retry-After: 10` (an engine was stuck in a step and the server restarts in place, `--watchdog`) |
| 507 | `insufficient_memory` with `Retry-After: 1`: the RAM limit (`--ram`) had no room for the request's state while it ran, its K and V beyond VRAM or the place of a checkpoint of its recurrent state, with the prompt cache given up; the request ended (in a stream, as an error event), the model serves on |

Errors have OpenAI's shape `{"error": {"message", "type", "param", "code"}}`,
and Anthropic's `{"type": "error", "error": {"type", "message"}}` on `/v1/messages`.

## Chat and completions

`/v1/chat/completions` and `/v1/completions` take the same fields, except the
prompt and those marked "chat".

| Field | Meaning | Notes |
| --- | --- | --- |
| `messages` | chat: the conversation | roles `system` (or `developer`), `user`, `assistant`, `tool`; `content` a string or parts `text`, `image_url` and `file`; also `name`, `tool_call_id`, `tool_calls`, `reasoning_content` (or `reasoning`, `reasoning_text`, `thinking`: the names other servers give it; two with different texts are refused) |
| `prompt` | completions: the text | one string (or an array of one string); token ids and several prompts are refused |
| `max_tokens`, `n_predict`; chat: `max_completion_tokens` | the most tokens of the reply | `-1` is no limit of its own; `0` is refused, except `n_predict: 0`, which reads the prompt and writes nothing ([llama.cpp's web UI](#llamacpps-web-ui)); held to `--max-tokens-limit`; names that give different values are refused |
| `stop` | stop strings | a string or an array; not empty |
| `stream`, `stream_options.include_usage` | Server-Sent Events; a usage chunk at the end | `include_obfuscation` and `continuous_usage_stats` only `false` |
| `return_progress` | a stream says how far the prompt has got (llama.cpp's member) | see [Prompt progress](#prompt-progress); changes nothing without `stream` |
| `sse_ping_interval` | the seconds of silence after which a stream sends a ping (llama.cpp's member) | whole seconds; `0` or `-1`: no pings; default 15 |
| `timings_per_token` | the last chunk of every step of a stream has `timings`, the reply's so far (llama.cpp's member) | no hash and no drafts before the end; changes nothing without `stream` |
| `n`, `n_cmpl` | completions of one prompt | 1 to 16; the prompt is read once; both with different values are refused |
| `logprobs`, `top_logprobs`; `n_probs`, `post_sampling_probs` | probabilities of the tokens, in OpenAI's or llama.cpp's form | chat: `logprobs: true` and 0 to 20 alternatives; completions: `logprobs` is the number; `n_probs` (`0` is none) with OpenAI's fields must ask for the same, and the answer is then llama.cpp's |
| `priority` | the request's priority | see [Priorities](#priorities) |
| `lora` | the LoRA adapters this request applies: an array of `{id, scale}` objects | `id` is the adapter's number as `/lora-adapters` lists it; `scale` defaults to 0; an adapter left out has scale 0; omitted or empty uses the global scales. Different requests may use different adapters or scales at once. Needs `--lora`; an unknown id is a 400 |
| `draft` | `false` turns drafting off for this request | default `true` |
| `cache_prompt` | `false`: the request neither starts from the prompt cache nor leaves anything in it (llama.cpp's) | default `true`; see [The same request again](#the-same-request-again) |
| `continue_final_message`, `add_generation_prompt` | chat: continue the last assistant message, or begin a new turn | a last assistant message is continued by default, unless it calls tools |
| `user`, `metadata`, `store`, `service_tier`, `prompt_cache_key`, `safety_identifier` | bookkeeping | accepted, without effect |

The sampling fields are the fields of the options in
[options.md](options.md#defaults-of-request-fields), with their ranges and
defaults (`temperature`, `top_k`, ..., `samplers`, `seed`). A request's own
value holds; where it leaves a field out, the option or preset key holds, then
the main model file's `general.sampling.*` keys (`temp`, `top_k`, `top_p`,
`min_p`), then the engine's own value. A request that names no temperature is
not greedy when the model file or an option sets one; `"temperature": 0` is
greedy. And:

| Field | Notes |
| --- | --- |
| `typical`, `typ_p`, `repetition_penalty` | other names of `typical_p` and `repeat_penalty` (`typ_p` is llama.cpp's web UI's name for typical sampling, which llama.cpp's own server ignores and Ares reads as `typical_p`); two names of one field with different values are refused |
| `top_k`, `seed`, `repeat_last_n` | `top_k` `0` or `-1` is no cut; `seed: -1` draws a seed of its own; a window of `-1` (the whole context) is refused |
| `samplers` | also llama.cpp's string of letters |
| `logit_bias` | an object (OpenAI) or a list of `[token, bias]` pairs (llama.cpp); a token is an id or a text; `false` bans it; at most 1024 |
| `ignore_eos`, `min_keep` | the reply does not end at the end token; `min_keep` is 0 or 1 |
| `backend_sampling` | llama.cpp's choice of where it samples, whose draws are the same; Ares samples on the device: a boolean, without effect |

Accepted without effect, since they change nothing for this server: cache
markers (`cache_control` on a message, a part, a call or a tool, and
`prompt_cache_breakpoint` on a part; the server starts every prompt from the
longest prefix it kept, with or without them), `detail` of an `image_url` (an
image is read at the size the model's vision tower takes), and `index` of a
call (its place in a stream). Refused by name: other members of a message
(`audio`, `refusal`, `function_call`, `reasoning_details`, ...), of a part, a
call (`extra_content`, calls that are not of a function) or a tool
(`defer_loading`), names of tools given twice, and more than 128 tools or 1 MiB
of tool JSON in one request.

Also refused: `best_of` other than 1, `echo: true`, `suffix`, the legacy
`functions` and `function_call`, a cut of the prompt to its last tokens
(`truncate_prompt_tokens`, `truncate`; `/v1/responses` cuts whole turns), adaptive-p (`adaptive_target`,
`adaptive_decay`), and tools and thinking fields on `/v1/completions`, which has
no chat template.

The answer has OpenAI's shape and more: `usage.prompt_tokens_details.cached_tokens`
(the part of the prompt the prompt cache gave), `usage.completion_tokens_details.reasoning_tokens`,
`usage.context_limit` and `usage.context_remaining` (the most context the request could hold,
the model's own (past it, what YaRN reaches under `--max-request-context`), the pool's and `--max-request-context`'s, whichever is smallest, and what it had
left when it ended: 0 for a reply that ended at the limit; a client can compact its conversation
at a share of the limit; in a stream they come with the usage chunk),
`timings` (llama.cpp's fields: `cache_n`, `prompt_n`, `prompt_ms`, `predicted_n`,
`predicted_ms`, their milliseconds per token and rates,
`draft_n` and `draft_n_accepted`, the request's own drafts, and `token_hash`, a
hash of the reply's token ids; `prompt_ms` runs from the request's start in the
engine, after its wait in line, to its first token, as llama.cpp's does), and `stop_reason` with the stop string that ended
the reply. A request that asked for more tokens than `--max-tokens-limit` gets the
limit, and its response the header `x-ares-max-tokens-limit` with it.

### The same request again

At temperature 0 the same request gives the same text, with these limits of
the prompt cache:

| Request | Same text every time? |
| --- | --- |
| computes its whole prompt itself (nothing of it in the cache, or `cache_prompt: false`) | yes, with the cache or without |
| starts from the cache | not always: it can part at a near tie from a request that computed everything, and from another request that also starts from the cache |

<details><summary>Why, and what it costs</summary>

- **A request that computes everything.** A page of its text that the cache
  already holds, because an earlier request generated the same text, does not
  take the place of the page the request computed. The cache keeps the
  request's page instead, or, while another request reads its copy, both.
  That costs one page of K and V more while the request runs (about 3 MiB over
  the two cards for the 27B at `--kv q5`), so identical requests at the same
  time hold a copy of their shared text each.
- **A request that starts from the cache** reads what the cache holds as it is
  stored. The rows after a checkpoint are computed again in steps of other
  sizes, which round differently. With `--kv q7` to `q4`, the newest cells
  before the point where it resumes may be read in their converted form where
  the request that computed them read them exact. The cells' form changes as
  later requests read on, so two requests that both start from the cache can
  part too.

</details>

## Messages

`/v1/messages` is served as the chat request that asks the same.

| Field | Notes |
| --- | --- |
| `model`, `max_tokens` | `max_tokens` is required (not on `count_tokens`) and at least 1; `model` as on every route (above) |
| `temperature`, `top_p`, `top_k`, `stream` | as on the chat route; other sampling fields are refused |
| `system` | a string or text blocks |
| `messages` | `user`, `assistant` and `system` turns, a string or blocks. User: `text`, `image`, `tool_result` (text and images; `is_error` puts `Error: ` before the text). Assistant: `text`, `thinking`, `redacted_thinking` (kept out of the prompt), `tool_use`. A later `system` turn becomes a user turn for templates that take the system message first only. A last assistant turn is a prefill, which the reply continues |
| `tools` | `name`, `description`, `input_schema`; `type: "custom"`, `strict` and `eager_input_streaming` are accepted |
| `tool_choice` | `auto`, `any`, `tool` with `name`, `none`; `disable_parallel_tool_use` |
| `thinking` | see [Thinking](#thinking) |
| `stop_sequences` | stop strings; `stop_reason` is `stop_sequence` and `stop_sequence` names it |
| `lora` | the LoRA adapters and scales of this request, as on the chat route |
| `sse_ping_interval` | llama.cpp's member: the seconds of silence before a `ping` event; `0` or `-1`: none |
| `output_config` | `format: {"type": "json_schema", "schema": ...}`; `effort` is the reasoning effort |
| `context_management` | the edits `clear_thinking_20251015` and `clear_tool_uses_20250919`, as Anthropic's service makes them; the response's `context_management.applied_edits` lists those that changed the prompt, with what they cleared; `count_tokens` adds `context_management.original_input_tokens`, the count before the edits |
| `cache_control` | accepted on the body, blocks and tools, without effect: every prefix is cached anyway |
| `metadata`, `service_tier` | accepted, without effect |

Refused: `document` blocks at a URL or with citations (a text document and a PDF are read, see
[Documents](#documents)), citations, tools that Anthropic's service runs
(`web_search_...`, `bash_...`) and their blocks, `mcp_servers`, `container`,
`defer_loading: true`, images from a URL, and other edits of `context_management`.
The usage has `input_tokens` (the prompt less what the prompt cache gave),
`cache_read_input_tokens` (from the prompt cache), `cache_creation_input_tokens`
(always 0), `output_tokens`, and at the end of a message (`message_delta` of a stream)
`context_limit` and `context_remaining`: the most context the request could hold and what it
had left, as on the chat route.

## Responses

`/v1/responses` is served as the chat request that asks the same. It keeps no
state: every response says `"store": false`.

| Field | Notes |
| --- | --- |
| `model`, `temperature`, `top_p`, `stream`, `priority`, `return_progress`, `sse_ping_interval`, `timings_per_token` | as on the chat route; other sampling fields are refused |
| `instructions` | a system message |
| `input` | a string, or items: messages (`user`, `assistant`, `system`, `developer`; parts `input_text`, `output_text`, `input_image`), `function_call`, `function_call_output`, `reasoning` |
| `tools`, `tool_choice`, `parallel_tool_calls` | functions only; `tool_choice` `auto`, `none`, `required`, `{"type": "function", "name"}` |
| `max_output_tokens` | at least 1; a reply it cuts is `incomplete` |
| `lora` | the LoRA adapters and scales of this request, as on the chat route |
| `reasoning` | `effort`; `summary: "auto"` is accepted, no summary is written |
| `thinking_token_budget` | a budget of thinking tokens (vLLM's field) |
| `text.format` | `text`, `json_object`, `json_schema` |
| `include` | `reasoning.encrypted_content` is accepted and adds nothing |
| `truncation` | `disabled` (default): too long is an error; `auto`: the oldest whole turns leave until it fits |
| `stream_options` | `include_obfuscation: false` only |
| `store`, `background` | `false` only |
| `metadata`, `user`, `safety_identifier`, `service_tier`, `client_metadata`, `prompt_cache_key`, `prompt_cache_retention`, `prompt_cache_options` | accepted, without effect; `metadata` within OpenAI's limits: at most 16 pairs, keys of at most 64 characters, string values of at most 512 |

The usage has `input_tokens` (the whole prompt), `input_tokens_details.cached_tokens`,
`output_tokens`, `output_tokens_details.reasoning_tokens` for a model that thinks,
`total_tokens`, `context_limit` and `context_remaining` (as on the chat route); the response
carries `timings` as on the chat route.

Refused: `previous_response_id`, `conversation`, `item_reference`, `prompt`
templates, `top_logprobs`, `max_tool_calls`, tools that are not functions,
`input_audio`, files and images by `file_id`, files by `file_url`, `text.verbosity`,
`reasoning.summary` `concise` and `detailed`, and the chat route's own fields
(`messages`, `max_tokens`, `response_format`, `reasoning_effort`, `top_k`, ...).

## Priorities

A request has a priority, a whole number from -2147483648 to 2147483647; a lower
number goes first; the default is 0. It is the body's `priority` on the chat,
completion and Responses routes, or the header `x-ares-priority` on every route
that generates (for clients that cannot add a field, such as Claude Code with
`ANTHROPIC_CUSTOM_HEADERS`). A body and a header that differ are refused.

| Place | What a better priority gets |
| --- | --- |
| the line | it is taken first; within one priority the prompt with the least left to compute goes first, but at most 32 later requests start before one that waits (starts of a worse priority count too) |
| a full device | running requests whose priority is worse by more than 10 give way (see below); their state goes to the prompt cache and they resume later |
| a step | its rows go first; a prompt that outranks every generating request is read at once; a prompt of a worse priority than a generating one takes a third of the time at most, so that the better request keeps about two thirds of its pace (of the same priority, `--generation-floor` is the rate it keeps) |
| a full `--queue` | it takes the place of the worst waiting request of a worse priority (which gets 503), else it is refused itself |

A running request gives way only to a request whose priority is better by more
than 10 (a difference of 11 or more; a request 10 better waits), as in SGLang,
whose `priority_scheduling_preemption_threshold` is 10 and strictly exceeded
too. SGLang takes a higher number as better unless it is started with
`--schedule-low-priority-values-first`; Ares always takes the lower, which is
that setting. The threshold is no server option. The price is that a request
that is better by 1 to 10 does not take a running request's place: it waits for
a free place, which was 7 to 13 seconds in the measurement (a request 5 better
than one that was generating 300 to 600 tokens; one that gave way lost only
about 0.3 s, and no work). So use differences of more than 10 where a request
must go before one that already runs; smaller ones still order the line, the
rows of a step and the prompts. See `docs/dev/experiments/server.md`.

## Thinking

| Control | Chat and completions | Messages | Responses |
| --- | --- | --- | --- |
| on or off | `chat_template_kwargs.enable_thinking`; `reasoning_effort: "none"` or `"off"` is off | `thinking.type`: `enabled` or `adaptive` on, `disabled` off | `reasoning.effort: "none"` is off |
| effort | `reasoning_effort` | `output_config.effort` | `reasoning.effort` |
| budget of tokens | `reasoning_budget_tokens`, `thinking_budget_tokens` or `thinking_token_budget` (`-1`: the model's default), `reasoning_budget_message` | `thinking.budget_tokens` | `thinking_token_budget` |
| format | `reasoning_format`: `auto` or `none` | thinking blocks | a `reasoning` item |
| loop guard | `reasoning_loop_tokens`, `reasoning_loop_period`, `reasoning_loop_passages`; `repeat_run_tokens` also on completions | | |
| end it now | `/v1/chat/completions/control` with the stream's `id` and `"action": "reasoning_end"`; `reasoning_control` is accepted | | |

The defaults come from `--reasoning`, `--reasoning-effort`, `--reasoning-format`
and `--reasoning-budget-tokens`. An effort is a 400 when the chat template does not
read one, and a level the template refuses is a 400 that names the levels it takes,
except `high` and `medium` (Anthropic's and OpenAI's defaults), which then mean the
template's default (Flash-Next's template knows `low`, `medium` and `xhigh`, its
default; Qwen4-35B-A3B's knows `low`, `high`, its default, `xhigh` and `off`, so
`medium` is its `high`; Mistral 5 Nano's knows `low`, `high` and `max`, so `medium`
is its `high` and `none` is refused, as it cannot switch thinking off; DeepSeek-V4.1's
template gives `minimal` and `low` 50, `medium`, `high` (the default) and `xhigh` 75, and
`max` 100, takes a number from 1 to 100 as it is, and thinking can be switched off); Messages
takes `high` always, as the template's default.
`chat_template_kwargs.reasoning_effort`, as Qwen4's model card sets it, is taken by the same
rule when the template reads an effort (`reasoning_effort` wins when both are given). A
request that names a level thinks, also on a server started without thinking. A request
that turns thinking off is served without a level: the one of `--reasoning-effort` and one
it names beside it are dropped (Messages: `thinking.type: "disabled"` wins over
`output_config.effort`).
`"none"` is a 400 when the template cannot switch thinking off. A budget is a bound: when it is
spent, the budget's message and the end of the thinking are written and the
answer follows. A budget on a model without thinking is refused.

The loop guard is on for every reply. Thinking whose last 512 tokens go round one
cycle of at most 64 tokens is ended the same way (the end of the thinking is
written and the answer follows), and one token repeated 256 times ends a reply as
`length` does. A request or the model's options (`--reasoning-loop-tokens`,
`--reasoning-loop-period`, `--repeat-run-tokens`; a request's own value holds)
change those numbers: `reasoning_loop_tokens` is the stretch (`0`: no check) and
`reasoning_loop_period` the longest cycle, from 1 to 1024 and at most half of the
stretch (a request that sets the stretch below 128 sets the period too);
`repeat_run_tokens` is the run (`0`: none). A request for a model that does not
think is refused when it names `reasoning_loop_tokens`, `reasoning_loop_period`
or `reasoning_loop_passages`. A cycle of several tokens is never cut in an answer,
as a matrix of zeros is one.

A longer cycle, or one that changes a little each time round, needs the check for
passages that come again (`reasoning_loop_passages`, `--reasoning-loop-passages`):
a number from above 0 to 1, the share of the thinking's last 1024 tokens that lies
inside passages of 16 tokens that the thinking has three times or more, at which
it is ended. It is looked at every 256 tokens once the thinking is 1024 tokens
long, over the thinking's last 16384 tokens at most. It is off, because repeated
useful text (code, a table, a list with one shape) counts as repeated: raise the
share (`0.5` leaves a thinking that quotes itself) if it ends a thinking too soon.
`0` is off.
The control route ends the thinking of a running chat completion the same way at
once, as llama.cpp's does: `{"success": true}`, or `false` with a `message` when no
running completion of that id is inside its thinking. llama.cpp's
`reasoning_control: true` arms its route for a request; here every reply can be
ended, so the member is read for its type and says nothing more.
Other `chat_template_kwargs` are template variables; `messages`, `tools`,
`add_generation_prompt`, `bos_token` and `eos_token` are the server's.

Send the reasoning back (`reasoning_content`, thinking blocks, reasoning items):
the next prompt then begins with the cached one. On Messages,
`thinking.display: "omitted"` sends thinking blocks with an empty text whose
`signature` carries the thinking; `summarized` and `updates` get it whole.

## Tool calls

The reply is held to the tools by a grammar: the name is one of the request's
tools, the arguments follow the tool's JSON schema, string values with their
`pattern`, `minLength`, `maxLength` and `format`. The model's template may write
a call as tags around the name and each argument (Qwen3.8), as one JSON object
between tags, as a marker, the name and one JSON object that ends the call
(Mistral 5 Nano), as DeepSeek-V4.1's DSML block whose arguments say in their tag
whether the value is text or JSON, or in a channel named after the tool (Muse
Glimmer); the server reads the form off the template. No grammar can bind the
replies of Muse Glimmer: its calls are read as the model writes them, and a
namespace it makes up is taken off: `bash.bash`, `bash.exec` and
`functions.bash` are calls of the tool `bash`. In a namespace the request does
have (a tool `bash.run`), an unknown name such as `bash.exec` stays as the model
wrote it; only `bash.bash` is still `bash`.

Send tools in `tools` and their results in `tool` messages. The markers of a chat template are
read as text when a message spells them.

| `tool_choice` | The reply |
| --- | --- |
| `auto` (default) | free until the model opens a call; then calls only |
| `required` (Messages `any`) | calls from the first token of the answer, at least one |
| a named function | the same, every call of that function |
| `none` | text; the tools stay in the prompt |

`parallel_tool_calls: false` allows one call. A call the model opens inside its
thinking ends the thinking and is returned as a call. Calls stream as OpenAI
deltas, Anthropic `input_json_delta` or Responses argument deltas;
`finish_reason` is `tool_calls`. Tools for a model whose template writes calls in
a form the server cannot read are a 400 unless `tool_choice` is `none`, and so are
tools next to a structured-output field.

A model whose template writes its calls as one JSON object between tags sometimes
writes the object without the tags, bare or in a code fence. Where no grammar binds
the reply (`auto`), the server reads it back as a call when the reply begins with that
object (white space and the fence apart) and nothing but the object, or objects when
parallel calls are allowed, follows to the end of the reply; the name must be a tool of
the request and the arguments an object of its schema (known keys, the required ones,
values of the allowed kinds, within `enum`, `const` and the number and length bounds;
`pattern` and the inside of arrays and nested objects are not checked). Text before the
object (an explanation, an example), text after it or any mismatch leaves the reply as
text, byte for byte, and it counts in `ares_unread_tool_calls_total`.

## Structured output

| Field | Routes | Meaning |
| --- | --- | --- |
| `grammar` | chat, completions | a GBNF grammar |
| `json_schema` | chat, completions | a JSON schema; `{}` is any object |
| `response_format` | chat, completions | `text`; `json_object` (with an optional `schema`); `json_schema` with `json_schema.schema` (always enforced, as `strict: true`) |
| `output_config.format` | Messages | `{"type": "json_schema", "schema": ...}` |
| `text.format` | Responses | `text`, `json_object`, `json_schema` with `schema` |

`grammar` with another of them is refused. `json_schema` next to a
`response_format` gives way to the format's schema, as in llama-server (with
`json_object` without a `schema` it holds). The thinking stays free; the rule
binds the answer after it.

A schema with a number a grammar cannot hold is refused by name: an integer past 2^53
that is not exact as a double in `const` or `enum` (give such an id as a string), a
`maximum` below the 64-bit integers, or `multipleOf` of more than 1048576 together. For tools,
that `multipleOf` total counts every different value over all their arguments and tools once (a
value repeated costs once).

A schema whose merged copies would take more than 100 MiB, or whose patterns merged into one
string make one derivative pass 4096 branches, is refused with an error that names the schema
copies or the merged patterns. Comparing `patternProperties` costs the cube of their number in
an object; one schema may spend 32 million on that sum over all its objects (200 in one object
compile; 64 in each of a thousand objects is refused as too many to compare). At most two
grammars are compiled at once in a process, also when clients leave: a place is held until the
compile has ended, and while the prompt is tokenized.

## Images

Images need `--mmproj`; without it they are refused.

| Route | Form |
| --- | --- |
| chat | a part `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` (the URL may also be a plain string, or base64 alone) |
| Messages | a block `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`, in user turns and tool results |
| Responses | a part `{"type": "input_image", "image_url": "data:image/png;base64,..."}`; `detail` is accepted |

JPEG, PNG, GIF (its first frame), WebP and BMP are read; an alpha channel is
dropped, and no EXIF orientation or color profile is applied, as in llama.cpp.
An image has at most 16384 pixels a side and 64 megapixels, within the 64 MiB of
a body; one request carries at most 64 images and 256 MiB of decoded RGB pixels
together. Remote URLs are not fetched. One image becomes at most
`--image-max-tokens` tokens, and with Mistral 5 Nano one more at the end of each of its lines but
the last; a larger one is shrunk. Pictures that alone are more than one request may hold are refused
before one of them is prepared.

Video is not read. A `video_url` or `input_video` part (llama-server's names) is refused with a
400 that names the part and says why: its frames would have to be decoded, and no video decoder
under a licence Ares takes code under is part of it (llama.cpp uses ffmpeg). Frames sent as
images are read as pictures one by one.

## Documents

A text document, or the text of a PDF, goes into the prompt where the part that carries it stands, as a block
with the file's name before it and a line that ends it:

```
--- File: notes.txt ---
the text of the file
--- End of file ---
```

A blank line stands between the block and the text before and after it. It works with or without
`--mmproj`.

| Route | Form |
| --- | --- |
| chat | a part `{"type": "file", "file": {"filename": "notes.txt", "file_data": "data:text/plain;base64,..."}}` (OpenAI's part; the data may also be base64 alone) |
| Messages | a block `{"type": "document", "source": {...}, "title": "notes.txt"}` in a user turn, where `source` is `{"type": "text", "media_type": "text/plain", "data": "the text"}`, `{"type": "base64", "media_type": "text/plain", "data": "..."}` (also `application/pdf`) or `{"type": "content", "content": [text blocks]}`; a `context` is put before the text; `citations` may say `{"enabled": false}` |
| Responses | a part `{"type": "input_file", "filename": "notes.txt", "file_data": "data:text/plain;base64,..."}` in a message of the user |

What is read:

- **Text.** A media type of `text/...`, or of one of these formats that are text: `application/` with
  `json`, `xml`, `yaml`, `x-yaml`, `toml`, `javascript`, `x-javascript`, `typescript`, `x-typescript`,
  `x-sh`, `x-shellscript`, `sql`, `x-ndjson`, `ndjson`, `csv`, `x-csv`, `x-latex`, `x-tex`, or a subtype
  that ends in `+json`, `+xml` or `+yaml` (`application/ld+json`, `application/atom+xml`). Also
  `application/octet-stream`, or no media type at all, when the bytes are UTF-8 without a zero byte. A
  byte order mark is dropped.
- **A PDF.** The text of its pages, in the order of the pages with a blank line between pages, as the
  file's text operators place it: lines and words are as the file has them, and tables and columns are
  not laid out again. A PDF has at most 4096 pages, its extracted text at most 4 MiB, and its
  page content and font streams may inflate to at most 16 MiB together; one request's PDFs give
  at most 16 MiB of text and inflate at most 64 MiB together, and each stream loaded from the
  object and cross-reference data may inflate up to 16 MiB. A PDF is known by its media type
  (`application/pdf`) or its first bytes (`%PDF-`), never by its name (text that carries a `.pdf`
  name is read as text). Pictures in a PDF are not read.

Refused with a 400 that names the part:

- a PDF **without a text layer** (a scan, or pages that are pictures): its characters are not
  recognized, so send the text of the document;
- a PDF **with a password**, and one that does not parse, or that the parser fails on or takes longer
  than a minute for (the server reads a PDF in a process of its own, so such a file ends that request
  alone);
- a document of another type: `image/svg+xml` is refused too (an image type is not `application/`, even
  though SVG is XML text; send it as `text/plain` or `application/xml` to have the markup read), and so
  are `application/zip` and the like;
- bytes that are not UTF-8 or have a zero byte, in a part whose type says text or says nothing;
- a character set other than UTF-8;
- a document at a URL (`file_url`, a `source` of the type `url`, `http(s)://`), a file kept by id
  (`file_id`), and a data URL that is not base64.

The size is the body's (64 MiB) and the context's.

## Decisions

`POST /v1/systemone` answers typed questions about a `state` by choosing among
options, with no text generated ("Jev mode"), for every model. The request, the
answer and the errors are Flide's (TypeSafe's System One API), so a client of
Flide works unchanged.

| Field | Meaning |
| --- | --- |
| `state` | what the questions are about: text, or any JSON (written into the prompt as Python's `json.dumps` writes it); null when left out |
| `images` | the pictures the questions are about, as Flide takes them: a list of data URLs (`data:image/png;base64,...`) or base64 strings, placed ahead of the state in every question's prompt; the chat routes' checks hold (at most 64 images and 256 MiB of decoded RGB pixels over the body of a batch, remote URLs are not fetched), and a model without a vision tower (`--mmproj`) refuses them with 422 `images: this model reads text only` |
| `model` | the model's id or an alias; `jev-latest`, none or any other name: the one model the server serves (with several, none is a 422 that lists the ids, and `jev-latest` or another name no model has a 404) |
| `questions` | a map of question id to `{"type", "instructions", "criteria"}`: `choice` with `criteria` a map of option to description (1 to 256 options), `score` with a list of levels (1 to 256), `noul` with `{"true", "false"}` descriptions (optional); `instructions` (any JSON) optional |
| `requests` | instead of `state` and `questions`: a list of up to 1024 such requests, answered together; one that fails fails them all |

A question about a picture:

```json
{
  "state": "A photo from the door camera.",
  "images": ["data:image/png;base64,iVBORw0KGgo..."],
  "questions": {
    "who": {
      "type": "choice",
      "instructions": "Who is at the door?",
      "criteria": {"parcel": "someone with a parcel", "visitor": "anyone else", "nobody": "no one is there"}
    }
  }
}
```

The answer is `{"model", "answers", "usage", "meta"}`: a `choice` has the chosen
key, the `probabilities` of all options and a `confidence`; a `score` the
expected level (`score`), the `legend` as sent, the `probabilities` and a
`confidence`; a `noul` the probability of yes (`noul`). Numbers have six
places. `usage` counts `input_tokens` (the shared pictures and state once and
every question's rest) and one `output_tokens` a question; `meta` says how the
model read it (`prefix_tokens` shared, `branches`, `cached_tokens` of the state
from the prompt cache). Several requests answer `{"model", "results": [...]}`.

Every question is a prompt of its own: the request's pictures, then the state,
a blank line, the question with its options labeled (A to Z and two-letter
labels, `yes`/`no`, 0 to 9), thinking off, read at the first token of the reply
as vLLM's and Flide's `/v1/systemone` read a chat model. The questions share
the pictures and the state: they are computed once (or found in the prompt
cache) and forked into the questions, and the image tower reads a decision's
pictures once. A model that begins its reply with a channel of its own and cannot be told not to think (Muse Glimmer)
answers close to chance, with pictures and without. Errors are Flide's: 422 with `{"detail": [{"loc", "msg",
"type"}]}` for a request that cannot be served as written, 404 for a model that
is not served (with several models served), 429 with `Retry-After` when the
line is full, else `{"detail": "..."}`. The query takes `debias` and `debug`,
which a chat model has no use for. `files` is refused (422, in words that name
`files`); there is no streaming. Every answer carries `x-typesafe-request-id`
(the client's, or one of the server's).

## Streaming

| API | Events |
| --- | --- |
| chat, completions | `data:` chunks with deltas (`reasoning_content`, `content`, `tool_calls`), then `data: [DONE]` |
| Messages | `message_start`, `content_block_start`, its deltas and `content_block_stop` per block, `message_delta` with the usage, `message_stop`; `ping` while waiting |
| Responses | `response.created`, `response.in_progress`, the items' events, `response.completed` or `response.incomplete`; every event has a `sequence_number` |

A stream starts after the engine's first step, so a refused request still gets
an HTTP status, or after 10 seconds without it. A failure later is an error event.
A stream that has sent nothing for 15 seconds sends a ping (a comment line `:`,
on Messages a `ping` event); `sse_ping_interval` sets the seconds, `0` or `-1` none,
as llama.cpp's member does (its server's default is 30).

### Prompt progress

`return_progress: true` on a streamed `/v1/chat/completions`, `/v1/completions` or
`/v1/responses` request asks for llama.cpp's `prompt_progress` before the first
text: `{"total", "cache", "processed", "time_ms"}`, all tokens of the prompt, those
the prompt cache gave, those done with the cached ones, and the milliseconds since
the request started in the engine (its wait in line not counted). A client shows
`(processed - cache) / (total - cache)`, as llama.cpp's web UI does.

| API | Where it is |
| --- | --- |
| chat | a chunk with the role and no text (`delta: {"role": "assistant", "content": ""}`) |
| completions | a chunk with `text: ""` |
| Responses | a `response.in_progress` event, whose `response` has only its `id`, `object`, `created_at`, `status` and `model`: nothing of the request is said back once a step |

The first comes when the request starts in the engine (`processed` is `cache`),
one after every step that read rows of the prompt, and the last, with
`processed` equal to `total`, just before the first text; `processed` rises with
every one. That is when llama.cpp's server sends them, per batch of the prompt.
What Ares adds: the count of what is done follows the work, not the finished
rows. The rows a prompt that the cache holds runs again to rebuild the model's
state from a checkpoint are work too, so `processed` moves during them; and a
mixture, which reads a long prompt layer by layer as one step (a pass), says
how far the pass has got, by its layers and the pieces of each, about once a
second while it runs: `processed` is then `cache` plus that share of the
prompt's tokens, and moves through the pass where a count of finished tokens
would jump from nothing to all at its end. `/v1/messages` has no progress, as in
llama.cpp (Anthropic's API has no such member; it is refused there).

## Other routes

| Route | Fields and answer |
| --- | --- |
| `/v1/models` | `{"object": "list", "data": [...]}`; each model has `id`, `aliases`, `status` (`{"value": ...}`: `unloaded`, `loading`, `loaded`, `unloading` or `failed`, with a `reason` for a failure or a load that waits for room, and for a model that loads `load`: `{"phase": "planning", "uploading", "warming up" or "measuring", "bytes_done", "bytes_total", "elapsed_seconds", "doing"}`, with `first_start` as [below](#while-the-model-loads), the weights uploaded to the devices of the files' size, as a model whose experts stay on the SSD uploads less than that; the phase only moves forward: a mixture fills its tiers of experts (`warming up`) and measures the price of a step after its upload, a dense model measures its price while it uploads, and a load that tries drafters measures them), `last_load_seconds` (how long its last load took), `defaults` (what a request gets for the fields it leaves out: the option or preset key, the main model file's `general.sampling.*`, else the engine's own), `max_tokens_limit` if set, and `created` and `context_length` from its last load |
| `/lora-adapters` | `GET` answers `[{"id", "path", "scale"}, ...]` of the loaded model, without loading an unloaded one; `POST` takes an array of `{"id", "scale"}` entries and sets the global scales as llama.cpp does: every adapter not named is set to 0, an empty array turns every adapter off, and an entry without `scale` sets it to 0, answering `{"success": true}`; an unknown id or a malformed entry is a 400 and changes nothing. A request's own `lora` field overrides the global scales for that request. The global scales belong to the load: a reload or `idle-unload` starts them again at the `--lora` / `--lora-scaled` scales (or all 0 with `--lora-init-without-apply`). |
| `/props` | `model`, `build_info` (what the binary is, as `ares --version` prints it), `loaded`, `context_length`, `default_generation_settings` (`params`, `n_ctx`), `chat_template`, `chat_template_caps` (tools, reasoning, effort, `enable_thinking`, thinks by default), `reasoning` (its tags), `modalities` (`vision` true when the model was loaded with `--mmproj`, or its preset names one; `audio` false), `drafters` (Ares' own: `active`, the drafters the model drafts with, and `left_out`, each with `name`, `why` and `named`, true where `--drafters` named it); a model that is not loaded is described from its file without a load |
| `/tokenize` | `content` (a text, read as a completion prompt) or a chat request (`messages` and the chat fields); `parse_special: false` and `add_special` are refused; answers `{"tokens": [...]}`, with `with_pieces` `{"tokens": [{"id", "piece"}, ...]}` (the text, or its bytes where a token is not whole characters); at most 1,000,000 tokens and 16 MiB of pieces |
| `/detokenize` | `tokens`; answers `{"content": "..."}`; control tokens write nothing; at most 1,000,000 tokens and 16 MiB of text |
| `/metrics` | `ares_model_loaded` (1, or 0 alone for a model that is not loaded); `ares_drafters_active` (the drafters the model drafts with) and `ares_drafters_left_out` (those `--drafters` names that the load left out, with why in `/props`); the histograms `ares_request_queue_seconds`, `ares_request_prompt_seconds`, `ares_time_to_first_token_seconds`, `ares_time_per_output_token_seconds`, `ares_request_seconds`, and counters and gauges of requests, tokens, drafts, the prompt cache in RAM and on the SSD, a mixture's experts (among them `ares_expert_read_in_place_total`, the picks of experts the devices read where they lie in the RAM tier), and the pieces of steps that ran as CUDA graphs (`ares_graph_pieces_total`, `ares_graph_instances_total`, `ares_graph_failures_total`); the copies in VRAM of the blocks of K and V beyond VRAM, where the load keeps them (CUDA): `ares_far_block_reads_total` (the blocks the rows of steps read, a block counted for every row that reads it) of which `ares_far_block_hits_total` were read from a copy, `ares_far_block_copies_total` copied over the link and `ares_far_block_in_place_total` read over the link for want of a slot, and `ares_far_block_short_total` (the steps of a layer that had more misses than slots); `ares_requests_waiting` (the requests in line for a sequence now); `ares_thinking_tokens_total` (generated tokens that were thinking, over the replies that ended); `ares_unread_tool_calls_total` (the tool calls the model wrote that could not be read as calls and stayed text); `ares_vram_bytes{device="N"}` (the VRAM the model's engine holds of each device now, by its own books: its weights, K and V, buffers and drafters, and a mixture's expert slots, which give VRAM back and take it again while the model serves; the driver's own memory, a few hundred MiB in `nvidia-smi`, is not in it), `ares_ram_bytes` (page-locked RAM its engine holds now: the prompt cache's pages, the checkpoints of recurrent state and the tier of experts) and `ares_ram_limit_bytes` (its share of `--ram`), `ares_process_resident_bytes{kind="anonymous"|"file"|"shared"}` and `ares_process_swapped_bytes` (what the whole process holds in RAM by kind, Linux: its own memory, the pages of the model's files it maps, which the kernel drops when it needs the memory and `--ram` does not count, and shared memory; and its own memory in swap), `ares_expert_total_experts` (the experts the model has, beside `ares_expert_vram_experts` and `ares_expert_ram_experts`, and `ares_expert_outside_experts`: those neither holds, whose picks read the drive), `ares_drive_read_bytes_total{drive="nvme0n1",reads="experts"|"ngram"}` (the bytes each drive gave a mixture while it ran, its load included), `ares_drive_reads_total`, `ares_drive_busy_microseconds_total` (the time in which the drive was asked for something: the bytes over it are its rate), `ares_drive_demand_reads_total` and `ares_drive_demand_read_microseconds_total` (the reads a step waited for and the time they took at the drive, summed) and `ares_drive_files_dropped_total` (files that stopped giving reads and come from another copy since, `--model-copy`), all with the same labels; `ares_model_copy_bytes{drive="nvme1n1",file="..."}` and `ares_model_copy_ready_bytes` (what the copy Ares makes on that drive is to hold, and what of it is there and read from it), and `ares_last_load_seconds`. It is answered while a long step runs, from the statistics the engine kept when the step began and at every second of it (at most a second old, and never behind a figure it gave before), not after the step |
| `/models/load`, `/models/unload` | an unload takes new requests away and unloads the model when its running requests have ended; the next request loads it again. A model that is being unloaded when its load is asked for is loaded after that. Also with one `--model` (see [options.md](options.md#the-preset-file) for several) |

## While the model loads

A server of one model (`--model`) answers from its start. Until the model is loaded:

| Request | Answer |
| --- | --- |
| `/health`, `/v1/models`, `/props`, `/metrics` and all that is not named below | 503 in llama-server's form, `{"error": {"message": "Loading model: ...", "type": "unavailable_error", "code": 503}, "load": {...}}`, with `Retry-After` |
| `GET /models/sse` | the events of the load |
| what runs the model (`POST /v1/...`) | waits for the load and is answered then; at a first start that measures, 503 as above |

`load` has where the load is: `phase`, `doing` (in words), `elapsed_seconds`, `bytes_done`,
`bytes_total`, and at a first start that measures what is fastest `first_start` with `minutes` (the
most it takes, about), `step` and `steps`. A monitor or a proxy that waits for the 200 of `/health`
waits until the model answers. A server of several models answers 200 from its start, and
`/v1/models` has the same `load` for a model that loads.

## llama.cpp's web UI

llama.cpp's chat page (Llama Chat, `ui/apps/chat` in its tree) works against Ares: a chat with
thinking and tools, a reload of the page in the middle of a stream, the stop button and the router's
model list. Ares does not serve the page. Run it apart from the server, for instance with
`npx @ggml-org/llama-chat --server http://<ares>:<port>`, and start Ares with
`--cors-origins <the page's address>` (and `--api-key` when the network is not yours). Every route the
page calls, and what Ares answers, is in
[`docs/dev/studies/llama-webui-routes.md`](../dev/studies/llama-webui-routes.md).

- **Same origin.** `llama-chat --server` sends its chat, stream and slots calls to the origin that
  served the page, and its own static server answers them with a 405 (it is not Ares). Put a
  same-origin reverse proxy in front: it serves the page's files, passes `/v1/`, `/props`,
  `/slots`, `/tools` and `/models` to Ares, and you open the page at the proxy's address (no
  `--cors-origins` is needed then).
- **No `model`.** With one model served the page sends no `model` (its `/props` says role
  `model`), and Ares takes it for that one model; with several models it sends the name it
  picked from the list.

- **The stream that goes on.** A streamed `/v1/chat/completions` whose request has the header
  `X-Conversation-Id: <id>` is kept going when its connection ends (a page that is reloaded or
  closed), also while its model loads or its prompt is read. Without the header a stream ends with
  its connection. An id may end in `::<model>`; the lookup of an id finds its streams with a model too.

  | Route | Answer |
  | --- | --- |
  | `GET /v1/stream?conv_id=<id>&from=<byte>` | the bytes of the stream from that byte on, then what follows live, as `text/event-stream` |
  | `POST /v1/streams/lookup` with `{"conversation_ids": [...]}` | `[{"conversation_id", "is_done", "total_bytes", "started_at", "completed_at"}]` for those conversations only, so the streams of others cannot be listed |
  | `DELETE /v1/stream?conv_id=<id>` | the stop: the generation ends and the stream is dropped; 204, also for an id that has none |

  | Limit | Value |
  | --- | --- |
  | one stream | its newest 4 MiB; a request for a byte that is gone is a 400 |
  | all streams | 64 MiB of ordinary host memory, outside `--ram`; a stream that would go over drops its own oldest bytes |
  | kept after the end | 300 seconds |
  | number of streams | 256; one more, when all are running, streams as it would without the header |

  A new request of the same id ends the old stream once it has a stream of its own. A request that
  fails leaves no stream, and the old one goes on.
- **A prompt-only request.** `n_predict: 0` (chat and completions, not streamed, one completion) reads the
  prompt into the prompt cache and writes nothing: no content, `completion_tokens` 0,
  `finish_reason: "length"`, and the usage and `timings` of the prompt. The page sends it after a message
  ("Pre-fill KV cache") and after it compacts a conversation. `max_tokens: 0` is still refused.
- **`/props`** has what the page reads: `role` (`model`, or `router` with several models; without a model
  named the `/props` of a router is the server's own: `role`, `build_info`, `ui_agent`), `model_alias`,
  `total_slots` (`--parallel`), `modalities` with `vision`, `audio` and `video`,
  `chat_template_caps.reasoning_effort_levels` (the efforts the template honors, lowest first; empty for a
  template that reads none), the defaults in force (the option or preset key, the main model file's
  `general.sampling.*`, else the engine's own) under llama.cpp's names (`typ_p` beside
  `typical_p`), and `ui_agent`, true for a model whose template declares calls of tools: the page then
  runs its agent mode with the tools of the browser and the MCP servers it reaches itself.
  `cors_proxy_enabled` is false: the browser reaches MCP servers itself.
- **`typ_p`** is read as `typical_p`. llama.cpp's server reads only `typical_p`, so the page's setting
  never did anything there; here it works, and `1` (the page's default, when it sends it) is off.
- **The fill after a turn without thinking.** The page's prompt-only request (`n_predict: 0`, above)
  carries no `chat_template_kwargs`, also when the turn before it had thinking off. So the fill misses
  the prompt cache, and the next turn is not harmed. A client that wants the fill to hit sends the same
  `chat_template_kwargs` in it as in the turn; there is nothing to set on the server.

  <details><summary>Why it misses</summary>

  Without the kwargs the template writes its system text with its defaults, so the prompt is not the
  one of the turn: on Flash-Next the fill found 0 of 1548 tokens in the prompt cache and spent 5 s.
  The next turn's own request matches what the turn left in the cache. This is the page's request, so
  Ares does not guess the setting it left out.

  </details>
- **Not served, and the page does not offer them:** downloads of models from Hugging Face (`POST` and
  `DELETE /models` answer 501), tools the server runs itself (`/tools` is empty), the proxy for MCP
  servers (`/cors-proxy`), and audio input (the microphone).

## Keys and access

| Check | Rule |
| --- | --- |
| key | with `--api-key` or `--api-key-file`, every route but `/health` wants `Authorization: Bearer <key>` or `x-api-key: <key>` |
| `Host` | a server on a loopback address without keys answers only to `localhost` and to addresses; `--allowed-hosts` adds names |
| `Origin` | without keys, or with keys and `--allowed-hosts` names, a request a browser sends from a page of another site is refused; local pages, pages of the server's own name or of an `--allowed-hosts` name, and `--cors-origins` pass |
| CORS | answers to an origin of `--cors-origins` carry the CORS headers, and its preflight is answered without a key |

With keys, the key decides, unless `--allowed-hosts` names hosts: then names
and pages are checked as without keys. A server that listens beyond this machine without
keys warns at start. [features.md](features.md) lists what Ares can do.
