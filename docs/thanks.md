# Thanks

Ares takes what works best from the engines before it. Most of it was learned by reading their code and measuring against them, and the code it ports is named in [THIRD-PARTY-NOTICES](../THIRD-PARTY-NOTICES).

- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) gave GGUF and its
  weight types (`ares-quant` ports ggml's quantization code). They also gave the
  shape of many kernels and the server's API, and every test is held to them.
- [Piggidragon/llama.cpp](https://github.com/Piggidragon/llama.cpp) is the fork
  Ares grew out of: quantized flash attention, tensor split with peer-to-peer
  sums, MTP drafts and the conversation cache.
- [Strata](https://github.com/Niko1221/Strata) showed experts in VRAM, RAM and on
  the SSD on consumer cards.
- [TokenWing](https://github.com/runmyai/tokenwing) showed prompts read layer by
  layer and experts streamed.
- [vLLM](https://github.com/vllm-project/vllm),
  [SGLang](https://github.com/sgl-project/sglang) and
  [FlashInfer](https://github.com/flashinfer-ai/flashinfer) showed paged K and V,
  the prefix cache and scheduling.
- [ktransformers](https://github.com/kvcache-ai/ktransformers) and
  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) split experts between
  GPU and CPU.
- [DFlash](https://huggingface.co/z-lab) showed block drafters.
- [Unsloth](https://huggingface.co/unsloth) made the GGUF files, and the Qwen team
  made the models.

