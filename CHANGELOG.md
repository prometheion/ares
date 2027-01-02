# Changelog

One short line for each change, with its pull request. A pull request adds its line under
Unreleased, in its section. A release moves the lines under its version, and that section is
the release's notes.

## Unreleased

### Breaking changes

- Vulkan is for the GPUs CUDA and HIP do not run: integrated GPUs, Intel and older cards. On NVIDIA cards that CUDA runs it is slower (no device layouts), and two AMD cards on RADV hand rows over through the host (#653)
- A request that names no temperature is no longer greedy: it takes the server's options or the model file's `general.sampling.*` defaults (`temp`, `top_k`, `top_p`, `min_p`); `--temperature 0` or `"temperature": 0` brings that back (#588)

### Features

- NVFP4 files from llama.cpp's converter load with their scales, one a matrix or one an expert, and the 35B's n-gram table in FP8 (#580)
- AMD cards through ROCm's HIP with `--backend hip`, in builds with ROCm's compiler; RDNA 3 and RDNA 2 are for testers (#514)
- Cards of RDNA 4 run through HIP by themselves in such a build, where no other kind of card is beside them: with four agents an RX 9070 XT finishes 1.5 to 1.6 times as many turns a minute as through Vulkan (#583)
- Chat templates may use most of what other models' templates do (slices with any bounds, `%`, `range`, `strftime_now`, `break`, `set` blocks, many filters), and one that would run without end, fill the memory or crash the server ends with an error (#547)
- The release binary has the kernels for AMD's cards through HIP too (#584)
- Models run on an integrated GPU alone through Vulkan, tried on an Intel Arrow Lake: its RAM is counted once, and prompts are read in steps of about 5 s at most, as measured at load (#582)
- A mixture that fits its cards takes a longer context where the RAM bounds it: experts with a slot in VRAM are no longer booked for the RAM (#582)
- Tool calls that end with their JSON object (Mistral's form) are read and held to their schema, and reasoning_effort takes max where the template knows it (#585)
- A model's default context without `--context`: Qwen4 35B-A3B and Muse Glimmer 1.5 30B 262 144 tokens (Muse grows to 524 288 with `--parallel 8`); the first start of the 35B on several cards compares the splits once more (#591)
- Mistral 5 Nano (`nemochonk`), by name as `mistral-5-nano` (#603)
- Mistral 5 Nano drafts with its MTP block, which is fetched, on CUDA and Vulkan, on one card and split by layers (#609)
- Mistral 5 Nano reads images with `--mmproj mistral-5-nano`, which fetches its projector, on CUDA and Vulkan (#614)
- `ares_vram_bytes` in `/metrics` follows a mixture's expert slots while the model serves, by the engine's own books, without the driver's own memory (#625)
- A mixture reads its experts and its n-gram table from copies of the model on any number of drives with `--model-copy <DIR>`, each read from the drive that has it first; `/metrics` and the step profile say what each drive gave (#657)
- `--model-copy` takes a list of directories, and Ares copies a mixture's experts and its n-gram table there itself while it serves, each part used as soon as it is there and found again at the next load (#658)

### Performance

- NVIDIA's cards compute the experts of prompts faster: a cold prompt of 14K tokens starts its reply 9.5 % sooner (35B IQ3_XXS, RTX 4070), and four agents finish 5 % more turns a minute (#654)
- On Intel's GPUs the weight kernels run in the subgroups that spare their registers: Qwen3.5-0.8B replies 3 times as fast on the one tried, and the 27B in 2 bits, which did not load, does (#582)
- A mixture with hyper-connections reads prompts faster on CUDA: the 35B 16K tokens about 20 % on an RTX 5060 Ti (UD-Q4_K_XL, four agents take 12 % more turns a minute) and 9 to 16 % on an RTX 4070 with an RTX 3060 (IQ3_XXS) (#580)
- Its decode steps of 4 to 8 rows, as drafts and several requests make them, are about 4 to 16 % shorter on CUDA where the file has the stream mixers in Q8_0 (#580)
- Prompts of dense NVFP4 models on Blackwell (12.0) are multiplied in FP4 on both sides, where a load measures it faster: Muse Glimmer 1.5 30B reads twice as fast on an RTX 5060 Ti, an agent's prompts on a 9B take a third less time; what the rounding costs is in docs/user/models.md (#580)
- On one NVIDIA card dense models in small i-quants (`IQ2_XXS`, `IQ3_XXS`) read prompts faster: with a `--context` that leaves about 250 MiB free Muse Glimmer 17 to 19 % and the 27B 8 to 14 % on an RTX 4070, without one 5 % and 3 to 7 % (#571)
- On several NVIDIA cards dense models read prompts 5 to 18 % faster alone, and four at once 2 to 10 % sooner, where the context leaves 120 to 240 MiB free on each card (#571)
- Prompts of 27K tokens of the 27B on one NVIDIA card about 6 % faster at the same step, part of the gain above: no rest of a step reads the context alone (#571)
- A request of a few dozen tokens beside a long prompt is answered sooner on dense models when nobody generates (numbers in docs/dev/experiments/muse-glimmer-strata.md) (#571)
- Decode steps of a mixture on AMD cards through HIP no longer fall to about half speed for a while: they keep to one stream (#572)
- On several cards the first load of a mixture compares all of them, a range of layers on each and the main card alone, and keeps the fastest (#586)
- Qwen4-35B writes 2 to 6 % faster past the first 2051 tokens on two cards: a step no longer sends the lists the GPU writes itself (#587)
- Vulkan picks the cells that sparse attention reads 3 to 7 times faster past 131 072 tokens when it writes (#587)
- Prompts of Qwen4-35B on NVIDIA cards 1.5 % faster: its stream mixers are read in a quarter less time (#589)
- The CPU computes experts in MXFP4 (Mistral 5 Nano) with a kernel of their own (#605)
- A mixture no longer reads from the drive the experts that a guess names and VRAM holds already, and asks the drive 128 rows of its n-gram table at once instead of 32: on an RTX 4070 the 35B IQ3 reads 3 GB instead of 10 GB of the drive for four agents' 32 turns and finishes about 4 % more turns a minute (#652)
- Models with more than 8 query heads a KV head read K and V in RAM faster on CUDA, 12 to 15 times on an RTX 5060 Ti: Mistral 5 Nano keeps more experts in VRAM there and decodes 7 to 9 % faster at short lengths; cold prompts past 100K tokens are read 1.5 % slower (#606)
- Drafts of an MTP block are asked for and end by what the rows cost that verify them: for one request on an RTX 5060 Ti Qwen4-35B and Mistral 5 Nano write short replies, and replies behind 6000 tokens, 2 to 7 % faster (#624)
- With MTP drafts Qwen4-35B writes replies behind prompts of 9500 to 19 000 tokens about 10 % faster on an RTX 5060 Ti (#639)
- A load on Vulkan makes five pipelines fewer (#620)
- Prompts of Mistral 5 Nano whose experts are not all in VRAM are read 1.2 to 2.7 times as fast on an RTX 5060 Ti (300 tokens 1.2, 1000 to 2000 1.8, 6000 2.7, 24 500 1.5 times); four agents take twice as many turns a minute there, and 13 % more on Qwen4-35B: the CPU has a kernel for many rows of an expert and helps at every length, and a pass computes each expert for all its rows at once. Prompts of Flash-Next are read 2 to 3 % slower at `--ram 12G`, since the CPU's job now counts in the limit (#636)
- Sparse attention in mixtures scores its blocks on the tensor cores of NVIDIA cards from Ampere on when it reads a prompt (#636)
- A prompt that shares only the first part of a long earlier one resumes inside it where the experts need the RAM: on an RTX 4080 the 35B reads 280K tokens, half of them cached, in 53 to 56 s, 86 to 88 s before (#616)
- Prompts of Qwen4-35B (IQ3_XXS) on an RTX 4070 are read about 6 % sooner at 14K to 17K tokens: rows that pick much the same cells read them together (#655)
- Steps of a mixture of 9 to 32 rows, as drafts of several requests make them, are shorter on NVIDIA cards from Ampere on: the 35B's on an RTX 4070 about 12 % at 16 rows and 2 % at 32 (#655)

### Bug fixes

- On AMD cards through HIP the load no longer takes an upload for free when it prices experts in RAM, so the card may read the ones VRAM lacks itself (#514, #564)
- Through HIP a model loaded right after another left finds all of the VRAM it gave back, and what ROCm keeps for itself is counted before a plan, not warned of as lost (#546)
- A dense model split over several cards keeps the shares it measured and takes them at the next load, so a restart with `--cache` finds its prompt cache on the drive (#627)
- The rate of the drive a mixture reads its experts from was taken 4 to 45 times too low; the prompt cache's weighing against the experts in RAM and the read-ahead go by the true one (#657)

### Other

- The step profile counts the wait for the card and for missing experts as one number, and not partly as the expert store's work, and on AMD cards through HIP says what a step asks of HIP (#572)
- The recurrent layers, residual streams and early router of Mistral 5 Nano run in the mixture pipeline, on CUDA and Vulkan (#597)
- DeepSeek-V4.1-Flash has a CPU reference for the whole model and its DSpark drafter, held to llama.cpp on made-up files; the model does not run on a GPU yet (#598)
- Two tests on several cards no longer fail by rounding or on a busy machine (#601)
- A mixture stepped by hand, as in tests and tools, no longer frees its memory while a kernel still waits for the other card (#600)
- A study: the attention layers of the 27B and Muse Glimmer share too little for one small K and V code per token (#602)
- A study: a better input for the early routers names a third to a half more of the experts that only the drive holds (#607)
- The server's tests with real models expect what the server does today, and `ares_expert_read_in_place_total` is documented (#634)
- The unused `--mtp-window` option and the MTP links' window code are gone (#642)
- A study: a cache of n-gram rows larger than 16 MiB saves reads on agent runs up to about 256 MiB, but made no run faster on an RTX 4080; the replay that shows it is an example of `ares-io` (#635)
- The test of a branched DFlash tree in a mixture no longer fails now and then at a near tie (#644)
- The plain data of a step that the CUDA and Vulkan layers shared (the step record, sampler plans, attention records, image tower shapes and DFlash records) lives once in `ares-core` and `ares-sampler`, with the same bytes (#645)

## 0.1.2 - 2027-01-01

### Features

- Decisions (`/v1/systemone`) read pictures, with a model that has a vision tower (#641)
- A mixture split by layers drafts with its named DFlash2 drafter on the last device, alone and beside its MTP block (#646)

### Bug fixes

- With `--cache`, a stop or an unload frees the GPUs before the drive has the whole prompt cache, where `--ram` has room for what only they hold; the next load still waits until it is written (#651)
- A mixture no longer computes an expert from the wrong place in VRAM after long prompts that follow each other at once, which gave wrong numbers or ended the model with "writing K and V reported status 0x1" (#648)
- After a mixture gave VRAM back to other programs, the next short prompt no longer computes an expert from a slot it had not moved into yet (#648)
- A prompt whose reading another request interrupted no longer takes part of that request's text for its own where the CPU computes experts (#648)

## 0.1.1 - 2026-12-31

### Bug fixes

- A card whose memory is full while its kernels are loaded is named, with that reason; the message spoke of a missing function (#596)
- The self-check no longer takes a file of the 27B's MTP block alone for the model (#548)
- The first steps of a load no longer count as use of a mixture's experts, so those kept in VRAM and RAM follow real texts alone (#564)
- A download or a prompt cache on the drive is no longer taken for in use when a program was started while the one before it ended (#590)
- In chat templates `|length` of a text counts characters, as slices do, so a template that cuts a text by its length cuts one with umlauts in the right place (#614)
- A number that a chat template writes as it is keeps its digits: `1e-07` in an earlier tool call came out as `0.0` (#547)
- A model on a file system without direct reads (a RAM disk) no longer ends in a "misaligned address" on a CUDA card that reads experts in RAM (#564)
- A turn that parts from a cached one inside a page no longer ends the engine when `--split layer` left a device recurrent layers alone (#548)
- A JSON argument whose string holds the closing tag no longer ends at the tag and arrives whole (#595)
- The DFlash2 drafter of Qwen4-35B-A3B reads the state it was trained on: more of its drafts are right (#633)
- The markers a chat template writes for thinking, tool calls and results stay text when a message or a tool's result spells them (#628)
- With both cards on every layer, a long prompt could give a wrong answer (#631)
- With both cards on every layer, a request that came while a long prompt was read could stop the engine (#631)
- Vulkan: a prompt that continues from the middle of a 128-cell block (a prompt-cache hit, a chunked prompt) no longer fails with "a logit that is not finite" on the RTX 5060 Ti (#629)
- A small JSON schema that would take gigabytes to compile is refused, and at most two grammars compile at once, also when clients leave (#630)
- A long prompt or a large grammar no longer holds up other requests while it is tokenized (#579)

## 0.1.0 - 2026-12-29

### Features

- Release binaries for Linux x86_64, with CUDA or Vulkan chosen at run time (#478)
- Models: Qwen4-35B-A3B, dense Qwen4 and the text of Muse Glimmer 1.5 30B, beside Qwen3.8 27B and Flash-Next (#188, #263, #271, #431)
- AMD GPUs through Vulkan: dense models, mixtures, K and V in RAM, images; Intel and integrated GPUs are not supported yet (#121, #293, #317, #459)
- CUDA on RTX 50 cards, and on RTX 20 and GTX 16 cards, which is not checked on such a card (#156, #295)
- Experts in VRAM, RAM and on the SSD, placed where a byte saves the most time; several mixtures share that room (#303, #316)
- K and V in RAM for long contexts on mixtures and dense Qwen4 (#201, #347)
- Splits over several GPUs by tensor or by layers, measured at load (#274, #277, #372, #422)
- Drafts from MTP blocks, DFlash2 and n-grams, verified as chains or trees (#222, #232, #283, #437)
- A prompt cache in RAM and, with `--cache`, on the SSD: an agent's next turn resumes from it (#97, #123, #352)
- Tool calls and structured output held by grammars (#114, #326, #353)
- Text and PDF documents in a prompt (#115, #226)
- Images on Muse Glimmer 1.5 through its projector, on CUDA and on Vulkan; video is refused by name (#480)
- LoRA adapters in llama.cpp's GGUF format (#443)
- Models and drafters by name, and `ares setup` (#151)
- One RAM limit for all page-locked memory, and a VRAM cap (#103, #217, #239)
- A self-check for hardware reports (#118)
- A log for people: a short start, one line a request, and a first start that says what it does and how far it is; the full log goes to `--log-file` (#531)
- The JSON log has fields for a load (context, formats, RAM, estimate, devices) and for a request's experts; `/v1/models` says how far a load is (#466, #470, #473)
- YaRN for a request longer than the model was trained for, where `--max-request-context` allows one (#475)
- The DFlash2 drafter on Vulkan, beside the model or on a card of its own (#489)
- Dense models split by layers over several Vulkan cards, also of two vendors (#532)
- The DFlash2 drafter and the MTP block of a dense model under `--split layer`, on CUDA and Vulkan (#532)
- `--vram` caps Vulkan devices too (#532)
- Without `--drafters` the first load measures the MTP block, DFlash2, both and none and keeps the fastest; Muse Glimmer drafts with DFlash2 by default (#519)

### Performance

- Replies on CUDA are a little faster: the kernels of a step start as one graph (#113, #348)
- Faster mixtures on CUDA: the kernels of the experts, the router and the stream mixers (#110, #112, #268, #279)
- A card reads experts it lacks straight from RAM where the load measures that faster (#243)
- Replies of mixtures are faster in very long contexts: sparse attention picks its blocks with a method from Strata (#298)
- A conversation too long for the context is cut to it with fewer token counts (#463)
- Mixtures on Vulkan read prompts much faster, in wide steps and layer by layer (#513)
- Decode of a mixture on Vulkan without a drafter about 8 % faster: less host work per kernel (#513)
- Prompts beside replies are read in larger steps, and the length of drafts follows what they cost at depth (#499)
- Prompts of a mixture that are not cached are read 3.5 % slower on CUDA: the price of replies that repeat, under Bug fixes (#494)
- The DFlash drafter's pass takes a fifth to a half less time on CUDA, 3 to 30 % less on Vulkan (#506)
- A mixture's prompt reads only the experts it needs from the SSD: an agent's turn on the 35B at Q8 reads 15 % less (#539)
- Agents on Qwen4-35B finish more turns a minute, on CUDA with IQ3_XXS, one RTX 4070 and `--ram 12G`: four about 20 %, eight 15 %, one 28 %; on Vulkan no gain was shown (#558)
- A long prompt lets later ones go ahead of it for at most about its own length, then it is read beside them in half of each step; a short one is still in the next step (#558)
- On Vulkan a mixture's reply beside idle conversations that fill VRAM is 5 to 8 % faster: the idle ones make room for it (#551)
- Muse Glimmer writes faster with its DFlash2 drafter, 6 to 53 % by text with UD-Q4_K_XL on a tensor split over two cards (#549)
- `--generation-floor` is 15 tokens/s by default, not 20: a 27K prompt beside a reply is read 11 to 17 % sooner on two dense models, and the reply writes slower meanwhile (#553)
- On Vulkan a mixture holds more experts in RAM: on NVIDIA the driver's heap but for 512 MiB, not three quarters of it, and on every card what does not fit there in ordinary RAM instead of on the drive (#576)

### Bug fixes

- On Vulkan a mixture no longer stops serving at a prompt that comes after a long request has ended (#551)
- `--split layer` of a small model with a large output head, such as Qwen3.5-0.8B, is no longer refused or failing at the first request: every card holds a layer (#532)
- `ares setup` says that Muse Glimmer is a dense model, not a mixture of experts (#485)
- With `--mmproj-weights vram` a dense model that no device holds beside its image tower is split, not refused (#485)
- `--drafters dflash` finds Muse Glimmer's drafter for a file of any of its quants, not only UD-Q4_K_XL (#495)
- `post_sampling_probs` of a token no rule allows no longer reads the length of its list from an earlier token (#536)
- A reply that begins with white space and then `<think>` has its thinking in the reasoning, not in the content (#524)
- Muse Glimmer files from older converters, which name the pre-tokenizer `llama4`, load (#521)
- A chat template whose channels end with a longer marker than its turns no longer ends the server at a load (#510)
- A JSON schema with a number the grammar engine cannot hold is refused by name; it could end or hold the server, or change an id past 2^53 (#523)
- A greedy reply is the same plain and streamed when drafts are verified as trees (#494)
- Within one start, a mixture's greedy reply repeats when the GPUs compute every expert of a step (#494)
- A PDF that breaks the parser is refused with a 400, and the server stays up (#494)
- A damaged PNG or WebP that makes its decoder fail is refused with a 400; it ended the server (#526)
- `--cache` on a directory with other folders in it no longer deletes them past `--cache-size` (#509)
- A thin or small image that came out over `--image-max-tokens` is cut to it, not refused (#504)
- A tool call right after a `{` in the text is read as a call however the stream is cut (#525)
- PDFs that take long to read no longer keep every other request and stream waiting (#502)
- `n` completions hold one copy of a large prompt and its tools, not `n` (#461)
- Clearing old tool results (`context_management`, `clear_tool_uses_20250919`) takes one pass and clears their images too; a request may ask for it once (#464, #511)
- An NVFP4 or FP8 file whose matrices have scales other than 1 is refused by the scale's name; scales of 1 load (#468)
- A prompt that differs from an earlier one only near its end resumes there, and is not read again as a whole (#529)
- Agents that take turns on a mixture whose experts do not all fit resume from the prompt cache; without `--cache` the RAM for that grows with `--parallel` (#537)
- With `--cache`, prompts that wait for the drive no longer wait for ever, and no longer end another request's reply early (#529)
- On Vulkan a dense model no longer writes 4.5 times slower in long contexts after some loads (#498)
- The first load with `--drafters dflash` and a free card ends its measurement of where the drafter is faster within minutes (#498)
- Muse Glimmer takes less VRAM with `--kv q7` to `q4` than with `q8`, as it should, and reads prompts in whole steps (#520)
- A server that drafts with an MTP block no longer keeps short chains, and slower replies, for as long as it runs after a few unlucky drafts (#519)
- With several requests at once a dense model's MTP block no longer drafts one request from another's state (#519)
- The prompt cache takes RAM from the experts only as it fills; a few pages took nearly all of it, and an agent's turns could run at half speed (#508)
- The prompt cache on a slow drive drops entries instead of making running requests wait (#512)
- A log file on a busy drive no longer stops the requests that run (#512)
- A longer prompt no longer waits without end for a free place while shorter ones keep coming: after 32 later requests it goes first (#534)
- On Vulkan a dense model's speed varies much less from load to load, and drafts have the right length after a cold start (#538)
- A chat template whose tool calls close with characters outside ASCII no longer ends the server at a request with tools (#559)
- Without a usable GPU, Ares and `ares setup` say once what CUDA and what Vulkan lack and what to install (#559)
- `ares setup` names every drafter it will fetch, and always shows how far a drafter's download is (#559)
- A tool's schema may refer to any place in itself, by pointer, `$id` or `$anchor`, not only to its definitions; such a request was refused with a 400 (#562)
- A tool whose schema is a union that names itself many times no longer holds the server for minutes (#562)
- A JSON schema whose references go hundreds of schemas deep no longer ends the server (#562)
- A schema, a GBNF grammar or tools too large for the grammar engine are refused with a 400; they ended the server (#562)
- Control tokens spelled in message text, names, tool definitions and results, or template variables stay text in chat prompts (#599)
- A context of a million tokens is written with both its spaces in the recommendation of a model (#562)
- Muse Glimmer's tool calls reach the client under the tool's name when the model makes up a namespace, as `bash.bash` for `bash`, which it did in one of six first calls (#569)
- `POST /models/load` for a model that is being unloaded loads it afterwards; the answer was success and nothing followed (#565)
- A mixture with the MTP block and DFlash2 together, or with the MTP block and `--kv` below `q8`, no longer stops with "writing K and V reported status 0x1" after a long prompt whose answer was one token (#573)
- On Vulkan a request without room in the memory the devices reach says so and no longer asks for more --ram (#581)
- Of a load and an unload asked for by name the later one counts at any moment, and no request loses its model to an unload that begins as it comes (#567)

### Other

- `tools/agent-load.py` compares engines by the throughput of several agents at once (#479, #484, #493)
- Requests' parsing and work bounded against untrusted input (#416, #417, #418)
- From 0.1.0 on `main` takes fixes, and everything else goes to `dev/0.2` (#497)
- CI builds every kernel and shader on a machine that is not the author's (#3)
- A test resumes Muse Glimmer from the prompt cache past its attention window (#505)
- Tests no longer depend on the build folder, on each other or on where a reply ends (#503)
- The tests that take the 27B ask it without what is meant for the made-up model, and pass again (#550)
- The test of drafts beside a paused prompt pass no longer fails at a near tie, and a second one compares the bits (#563)
- The user documents recommend `--cache` for agents and long conversations, and say what it costs (#559)
- The results of 0.1.0 against Strata and llama.cpp, for one request and four agents (#560)
- The results of 0.1.0 on an RTX 5060 Ti against Strata and llama.cpp, over the RAM each engine gets (#575)
- `tools/turing-kit/run.py` checks and times the kernels on an RTX 20 or GTX 16 card and packs the result to send (#578)
