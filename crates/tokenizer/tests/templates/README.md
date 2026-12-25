# Chat templates of many models

The files are `models/templates/*.jinja` of [llama.cpp](https://github.com/ggml-org/llama.cpp) at
commit `50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb`, unchanged, under its licence (MIT, see
`THIRD-PARTY-NOTICES` at the root). llama.cpp took them from the models' own repositories; three say in
their text that they are Unsloth's and under the Apache License 2.0 (`HuggingFaceTB-SmolLM3-3B`,
`unsloth-Apriel-1.5` and `unsloth-mistral-Devstral-Small-2507`). The four `*-tts.jinja`
are left out: they belong to speech models, and one of them is 155 KB of pronunciation rules.

They are the test set of the template dialect. `tests/collection.rs` holds the list of the files that
do not load and why, and the list of the prompts that differ from llama.cpp's. To take a newer
collection, copy the files, name the commit here, build `tools/reference/reftpl` from it and run
`tests/golden/generate_collection.py`. The tests then say what is new in the lists.
