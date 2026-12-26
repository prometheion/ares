# Changelog

One short line for each change, with its pull request. A pull request adds its line under
Unreleased, in its section. A release moves the lines under its version, and that section is
the release's notes.

## Unreleased

### Breaking changes

### Features

- Release binaries for Linux x86_64, with CUDA or Vulkan chosen at run time (#478)
- Qwen4-35B-A3B, dense Qwen4 and Muse Glimmer 1.5 30B text (#188, #263, #271, #431)
- AMD GPUs through Vulkan: dense models, mixtures, K and V in RAM, images; Intel and integrated GPUs are not supported yet (#121, #293, #317, #459)
- CUDA on Blackwell (12.0), and on Turing (7.5) untested (#156, #295)
- Experts in VRAM, RAM and on the SSD, placed by value per byte, one pool for several models (#303, #316)
- K and V in RAM for long contexts on mixtures and dense Qwen4 (#201, #347)
- Splits over several GPUs by tensor or by layers, measured at load (#274, #277, #372, #422)
- Drafts from MTP blocks, DFlash2 and n-grams, verified as chains or trees (#222, #232, #283, #437)
- A prompt cache in RAM and on the SSD that agent turns resume from (#97, #123, #352)
- Tool calls and structured output held by grammars (#114, #326, #353)
- Text and PDF documents in a prompt (#115, #226)
- Images on Muse Glimmer 1.5 through its projector, on CUDA and on Vulkan; video is refused by name (#480)
- LoRA adapters in llama.cpp's GGUF format (#443)
- Models and drafters by name, and `ares setup` (#151)
- One RAM limit for all page-locked memory, and a VRAM cap (#103, #217, #239)
- A self-check for hardware reports (#118)
- A log for people: a short start, one line a request, and a first start that says what it does and how far it is; the full log goes to `--log-file` (#531)
- The JSON log has a request's experts, and `/v1/models` the phase of a load (#470, #473)
- The JSON log has a load's context, formats, RAM, estimate and a mixture's devices as fields (#466)
- YaRN for a request longer than the model was trained for, where `--max-request-context` allows one (#475)
- AMD cards through ROCm's HIP with `--backend hip`, in builds with ROCm's compiler; for testers, one RX 9070 XT ran it (#514)
- The DFlash2 drafter on Vulkan, beside the model or on a card of its own (#489)
- Dense models split by layers over several Vulkan cards, also of two vendors (#532)
- The DFlash2 drafter and the MTP block of a dense model under `--split layer`, on CUDA and Vulkan (#532)
- `--vram` caps Vulkan devices too (#532)
- Chat templates may use most of what other models' templates do (slices with any bounds, `%`, `range`, `strftime_now`, `break`, `set` blocks, many filters), and one that would run without end, fill the memory or crash the server ends with an error (#547)
- Without `--drafters` the first load measures the MTP block, DFlash2, both and none and keeps the fastest; Muse Glimmer drafts with DFlash2 by default (#519)

### Performance

- Decode steps as CUDA graphs (#113, #348)
- Faster expert, router and stream mixer kernels on CUDA (#110, #112, #268, #279)
- Missed experts read in RAM by the card where the load measures it faster (#243)
- QSA's sparse attention selection after Strata's (#298)
- Conversations past the context cut after a few counts (#463)
- Mixtures on Vulkan read prompts in wide steps and layer by layer, on many-row expert kernels (#513)
- Decode of a mixture on Vulkan without a drafter about 8 % faster: less host work per kernel (#513)
- Prompts beside replies in larger steps, sized by a price of their own, and draft trees priced by the cells they read (#499)
- Cold prompts of a mixture on CUDA 3.5 % slower, the price of the repeatable expert sums under Bug fixes (#494)
- The DFlash drafter's pass takes a fifth to a half less time on CUDA, 3 to 30 % less on Vulkan (#506)
- A mixture's prompt no longer reads experts from the SSD on a guess: an agent's turn on the 35B at Q8 reads 15 % less from it (#539)
- On Vulkan a mixture's reply beside idle conversations that fill VRAM is 5 to 8 % faster: their pages change places with its own (#551)
- Muse Glimmer writes faster with its DFlash2 drafter, 6 to 53 % by text with UD-Q4_K_XL on a tensor split over two cards: the model's logit scale and soft cap no longer change what drafts are picked by (#549)
- A mixture with hyper-connections reads prompts about 20 % faster on CUDA: the 35B with UD-Q4_K_XL on an RTX 5060 Ti reads 16K tokens at 2,200 instead of 1,810 tokens/s, and four agents take 13 % more turns a minute (#0)
- Its decode steps of 4 to 8 rows, as drafts and several requests make them, are 5 to 15 % shorter on CUDA where the file has the stream mixers in Q8_0 (#0)

### Bug fixes

- On Vulkan a mixture's model no longer goes down at a prompt after a long request beside its conversation has ended (#551)
- `--split layer` of a small model with a large output head, such as Qwen3.5-0.8B, is no longer refused or failing at the first request: every card holds a layer (#532)
- `ares setup` says that Muse Glimmer is a dense model, not a mixture of experts (#485)
- With `--mmproj-weights vram` a dense model that no device holds beside its image tower is split, not refused (#485)
- `--drafters dflash` finds Muse Glimmer's drafter for a file of any of its quants, not only UD-Q4_K_XL (#495)
- `post_sampling_probs` of a token no rule allows no longer reads the length of its list from an earlier token (#536)
- A reply that begins with white space and then `<think>` has its thinking in the reasoning, not in the content (#524)
- A number that a chat template writes as it is keeps its digits: `1e-07` in an earlier tool call came out as `0.0` (#547)
- Muse Glimmer files from older converters, which name the pre-tokenizer `llama4`, load (#521)
- A chat template whose channels end with a longer marker than its turns no longer ends the server at a load (#510)
- A JSON schema with a number the grammar engine cannot hold is refused by name; it could end or hold the server, or change an id past 2^53 (#523)
- A greedy reply is the same plain and streamed when drafts are verified as trees (#494)
- Within one start, a mixture's greedy reply repeats when the GPUs compute every expert of a step: the routed experts add up in fixed point (#494)
- A PDF that breaks the parser is refused with a 400, and the server stays up (#494)
- A damaged PNG or WebP that makes its decoder fail is refused with a 400; it ended the server (#526)
- `--cache` on a directory with other folders in it no longer deletes them past `--cache-size` (#509)
- A thin or small image that came out over `--image-max-tokens` is cut to it, not refused (#504)
- A tool call right after a `{` in the text is read as a call however the stream is cut (#525)
- PDFs that take long to read no longer keep every other request and stream waiting (#502)
- `n` completions hold one copy of a large prompt and its tools, not `n` (#461)
- Clearing old tool results from a long conversation (`context_management`) takes one pass; `clear_tool_uses_20250919` may be given once (#464)
- Clearing old tool results (`clear_tool_uses_20250919`) clears their images too (#511)
- Through HIP a model loaded right after another left finds all of the VRAM it gave back, and what ROCm keeps for itself is counted before a plan, not warned of as lost (#546)
- An NVFP4 or FP8 file whose matrices have scales other than 1 is refused by the scale's name; scales of 1 load (#468)
- A turn that parts near the end of a long prompt resumes there again, and does not replay all of it (#529)
- Agents that take turns on a mixture whose experts do not all fit resume from the prompt cache; a conversation stays while its next turn is spared more than the experts in its room cost, and a checkpoint place is kept for each parallel request (#537)
- With `--cache`, prompts that wait for the drive no longer wait for ever, and no longer end another request's reply early (#529)
- On Vulkan every load of a card cuts attention for the multiprocessors its driver reports, or measures once where it reports none; some loads of a dense model decoded 4.5 times slower at depth (#498)
- The first load with `--drafters dflash` and a free card ends its measurement of where the drafter is faster within minutes (#498)
- Muse Glimmer's sliding layers keep only their window with `--kv q7` to `q4` too, so a smaller format takes less VRAM, and its checkpoints no longer cut a prompt's steps (#520)
- A server that drafts with an MTP block no longer keeps short chains, and slower replies, for as long as it runs after a few unlucky drafts (#519)
- With several requests at once a dense model's MTP block drafts each from its own hidden state (#519)
- The RAM tier of experts gives slots to the prompt cache only as the cache fills; it gave nearly all of them for a few pages, and an agent's turns could run at half speed (#508)
- The prompt cache on a slow drive drops entries instead of making running requests wait (#512)
- A log file on a busy drive no longer stops the requests that run (#512)
- A longer prompt no longer waits without end behind shorter ones that keep coming: after 32 later requests it goes first (#534)
- The self-check no longer takes a file of the 27B's MTP block alone for the model (#548)
- A turn that parts from a cached one inside a page no longer ends the engine when `--split layer` left a device recurrent layers alone (#548)
- On Vulkan the weight layouts of a dense model vary much less from load to load, and drafts are priced right after a cold start (#538)

### Other

- `tools/agent-load.py` compares engines by the throughput of several agents at once (#479, #484, #493)
- Requests' parsing and work bounded against untrusted input (#416, #417, #418)
- Branches from 0.1.0 on: `main` takes the fixes, `dev/0.2` everything else (#497)
- CI builds every kernel and shader on a machine that is not the author's (#3)
- A test resumes Muse Glimmer from the prompt cache past its attention window (#505)
- Tests no longer depend on the build folder, on each other or on where a reply ends (#503)
- The tests that take the 27B ask it without what is meant for the made-up model, and pass again (#550)
