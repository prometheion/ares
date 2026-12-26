# How Ares works

Ares in plain words. How each part is built is in [the developer documentation](../dev/README.md).

## Models larger than the card

Ares runs two kinds of models.

**A dense model** lives wholly on the GPUs, on one card or split over several.

**A mixture of experts** uses only a few of its experts for each token. So Ares does not need
the whole model on the card:
- the experts used most stay in VRAM;
- the next ones wait in RAM;
- the rest stay on the SSD.

When a token needs an expert that is not on the card, the CPU computes it from RAM while the GPU
goes on, or the GPU fetches it. Ares measures at load which is faster. It keeps measuring while it
runs, and moves memory to where a byte saves the most time: to experts, to the context, or to
the prompt cache.

## Long contexts in RAM

The attention of the mixtures (Flash-Next, Qwen4 35B-A3B), and of a dense Qwen4, reads only the
parts of the context that matter for each token. So their context can live in RAM, and the VRAM goes
to the model's weights. Long contexts fit beside a large model on one card.

## One memory limit

`--ram` is the one limit for the RAM Ares uses, all models together. Within it, Ares fills memory
in a fixed order:
1. the context of running requests;
2. the experts;
3. the prompt cache, which gives way first.

When other programs need memory, Ares gives some back, the prompt cache first. A request that
cannot get memory ends with a clear error, and the model keeps serving.

## Many requests at once

Several requests run side by side, each with its own context, and a request with a better priority
goes first. When all places are taken, the prompt in line with the least left to compute starts
next, but a longer one never waits for more than 32 of its priority that came after it. A long
prompt is read in pieces beside running answers, so they go on, though slower. When a conversation
comes back, its next turn starts from where it was. The prompt cache holds it in VRAM, in RAM, and
with `--cache` on the SSD, where it outlives a restart. Name `--cache` when agents or long
conversations use the server ([options.md](options.md#prompt-cache-on-the-ssd)).

## Several models at once

Several mixtures can be loaded at the same time. They share one expert cache. A model keeps its
most used experts and lends the rest. When a model is loaded beside others, they give it room
from their least used experts, and all models stay under the one `--ram` limit.

## Drafting

A model can guess the next few tokens cheaply and check them in one step. These guesses come from
the model's own MTP block, from a separate DFlash drafter, or from text seen before. Ares uses
drafts only where they make a step faster. Every guess is checked
against the model's own choice, so the answer changes only where two choices are nearly equal.

## Only the newest models

Ares runs the newest model architectures and keeps nothing for compatibility. A model, option
or GPU it does not support is refused by name. [models.md](models.md) lists the models, and
[hardware.md](hardware.md) the GPUs.
