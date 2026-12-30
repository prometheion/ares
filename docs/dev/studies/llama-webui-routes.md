# llama.cpp's web UI: the routes it calls, and what Ares does with each

Read on 2026-11-29 in a fresh clone of <https://github.com/ggml-org/llama.cpp> at commit
`f6d944f6d` (`ui/`, MIT). #61 was written against `d92ea9b`, when the UI was one app in
`tools/server/webui`; at `f6d944f6d` it is `ui/apps/chat` (Llama Chat) on four packages in `ui/lib`
(`ui`, `voice`, `harness`, `huggingface`), with the routes below. The UI is a static page: Ares does
not serve it. It runs apart from the server (`npx llama-chat --server http://<ares>:<port>`, or
`npm run dev` in `ui/apps/chat`, whose dev server forwards `/v1`, `/props`, `/models`, `/tools`,
`/slots` and `/cors-proxy`), so the server needs `--cors-origins <the page's address>` (see
[`docs/user/api.md`](../../user/api.md), "llama.cpp's web UI").

How it was read: every `fetch`, `apiFetch`, `apiPost`, `apiDelete`, `serverUrl` and `withBase` in
`ui/apps/chat/src` and `ui/lib/*/src`, the constants of the routes (`api-endpoints.constants.ts`,
`voice/src/constants.ts`), and the reading of every answer (`props.service.ts`, `models.service.ts`,
`chat.service.ts`, `tools.service.ts`, the stores). llama.cpp's own side (`tools/server`,
`server-stream.cpp`) was read for what a route answers.

## The routes

| Route | When the UI calls it | What it reads | Ares |
| --- | --- | --- | --- |
| `GET /props` (`?autoload=false`, `?model=<id>` for a router) | at start, on every retry while the server answers 503, after a model loads, to check a key | `role`, `model_alias`, `total_slots`, `modalities` (vision, audio, video), `default_generation_settings.params` and `.n_ctx`, `chat_template`, `chat_template_caps.reasoning_effort_levels`, `build_info`, `ui_settings`, `cors_proxy_enabled`, `ui_agent` | served; the members above are there (`role` is `router` for a server of several models, whose `/props` without a model names the server alone) |
| `GET /v1/models` | at start, and to refresh the list of a router | `data[]`: `id`, `aliases`, `status.value`, `context_length`; and when there, `architecture.input_modalities`, `tags`, `meta.n_ctx_train` | served (`id`, `aliases`, `status`, `context_length`, `created`, `defaults`; the members of llama.cpp's cache and downloads are left out, and the page does not need them) |
| `POST /models/load`, `POST /models/unload` | in router mode, a model chosen or unloaded | `{"success": true}` | served |
| `GET /models/sse` | in router mode, for the whole page's life (reconnects after 1 s) | `{"model", "event": "model_status", "data": {"status", "reason"?}}` | served |
| `POST /models`, `DELETE /models` | the model manager: download from Hugging Face, cancel or remove | `{"success", "error"?}` | answers 501: Ares serves the models its presets name and downloads none |
| `POST /v1/chat/completions` | every message; with the header `X-Conversation-Id` for a stream | the stream (chunks, `prompt_progress`, `timings`, `reasoning_content`, `tool_calls`), or the answer of a request with `n_predict: 0` | served; the header keeps the stream (below) |
| `POST /v1/chat/completions/control` | the button that ends the thinking | `{"success"}` | served (#62) |
| `GET /v1/stream?conv_id=<id>&from=<byte>` | after a reload, or when a tab comes back, for a stream that was running | the bytes of the stream from that byte, then what follows live | built: `replay.rs` |
| `POST /v1/streams/lookup` | at start and when the tab comes back, with the ids of the conversations of the sidebar | `[{conversation_id, is_done, total_bytes, started_at, completed_at}]` | built |
| `DELETE /v1/stream?conv_id=<id>` | the stop button | 204 | built; it also ends the generation |
| `GET /slots` (`?model=<id>`) | before a request that only fills the prompt cache (pre-encode, and after a compaction of a conversation) | `is_processing` of every slot; any error counts as idle | built: `id`, `n_ctx`, `is_processing` |
| `GET /tools` | at start, in a build with agent mode | a list of tools that the server runs; a 403 means the server's tools are off | `[]`: Ares runs no tools |
| `POST /tools` | a model's call of one of those tools | the result | 403 |
| `POST /cors-proxy` | icons and fetches of MCP servers, only when `/props` says `cors_proxy_enabled` | | not offered (`cors_proxy_enabled: false`): MCP servers are reached by the browser itself |
| `POST /v1/audio/transcriptions`, `/v1/realtime` (WebSocket) | the microphone of the page, only for a model that takes audio | | not called: `modalities.audio` is false, and the page then offers no microphone |
| `GET /config.json`, `GET /build.json` | at start | | the files of whoever serves the page, not of the server |
| `huggingface.co` | the models catalogue and the account | | outside the server |

`/health`, `/metrics` and `/v1/health` appear in the page's service worker as routes it never caches;
the page does not call them.

## What the UI sends in a chat request

The members of `ChatService.sendMessage` at `f6d944f6d`, all of them served: `messages` (with
`reasoning_content`, `tool_calls`, `tool_call_id`), `stream`, `return_progress`, `sse_ping_interval`,
`tools`, `model`, `reasoning_format`, `chat_template_kwargs.enable_thinking`, `reasoning_effort`,
`thinking_budget_tokens`, `reasoning_control`, `continue_final_message`, `add_generation_prompt`,
`temperature`, `max_tokens` (`-1` for none), `dynatemp_range`, `dynatemp_exponent`, `top_k`, `top_p`,
`min_p`, `xtc_probability`, `xtc_threshold`, `typ_p`, `repeat_last_n`, `repeat_penalty`,
`presence_penalty`, `frequency_penalty`, `dry_*`, `samplers` (a list), `backend_sampling`,
`timings_per_token`, and the user's own `custom` JSON. The sampling members are sent only when the
user or the server's defaults give them a value (`/props` `params`): every setting's default in the page
is `undefined`.

A request with `n_predict: 0` is the pre-encode: the page sends the conversation again without a
token to write, so that the server reads its prompt into its cache (`ChatService.preEncode`). It is on
when the user sets "Pre-fill KV cache after response", and after every compaction of a conversation.

## Decisions

- **`typ_p`** is read as `typical_p` (the page's name for typical sampling). llama.cpp's server reads
  `typical_p` only and ignores `typ_p`, so the setting never did anything there; Ares used to refuse it
  by name, which made every request of a user who touched the setting a 400. It is an alias like
  `typical`: two names with different values are refused. `/props` gives the default under both names,
  and the sampler list takes `typ_p` as before.
- **`GET /slots`** answers without a flag: it holds no prompt and no text, only the slots (`--parallel`
  of them) and whether a sequence runs in them (the first ones, by the engine's count).
- **`n_predict: 0`** reads the prompt and writes nothing: the answer has no content, `completion_tokens`
  0, `finish_reason: "length"` and the timings of the prompt (`cache_n`, `prompt_n`). It is not
  streamed and has one completion. The engine runs it as a request for one token that is dropped (the
  prompt cache keeps the prompt and that token); `max_tokens: 0` is still OpenAI's refusal.
- **`ui_agent`** in `/props` is true for a model whose template declares calls of tools. The page then
  runs its agent mode with the tools of the browser and the MCP servers it reaches itself (llama.cpp's
  `--ui-agent`), and the model's calls are Ares's own. `/tools` is an empty list, so the page does not
  offer server tools.
- **Stream replay** follows `server-stream.cpp`: one session per conversation id with a buffer of 4 MiB
  (the oldest bytes go first, and a client that asks for a byte that is gone gets a 400), a session
  kept 300 s after its stream ended, a lookup that answers only for the ids it is given and for their
  `<id>::<model>` forms, and the stop. Ares's differences are in the header of `replay.rs`.
- **Downloads of models, server tools, the proxy of the MCP servers and the microphone** are not
  served, and the page does not offer them while `/props` and `/models` say so.

## What was not tried

No browser was run (the machine has none). The calls above are replayed from the page's source by
`crates/server/tests/routes/webui.rs` on the host, and by `crates/server/tests/gpu/real_webui.rs` against a real model. The page
itself, against an Ares server, through a chat with thinking, tools and a reload, is owed: see the
list of tests that wait for a person at a browser in the pull request.
