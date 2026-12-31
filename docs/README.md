# The documents of Ares

They describe the engine as it is on `main` and change with it.

## For running Ares

| Document | What it is for |
| --- | --- |
| [`user/how-it-works.md`](user/how-it-works.md) | **Start here:** what Ares does, in plain words |
| [`user/quickstart.md`](user/quickstart.md) | Build, set up, run a model, a first request, Claude Code, logs and metrics |
| [`user/options.md`](user/options.md) | Every option and its default; the environment, config and preset files |
| [`user/models.md`](user/models.md) | The models and weight types Ares runs, models by name, K/V formats, drafters |
| [`user/hardware.md`](user/hardware.md) | GPUs, two cards and peer access, RAM, SSD |
| [`user/api.md`](user/api.md) | The routes and request fields of each API: priorities, thinking, tools, images |
| [`user/features.md`](user/features.md) | Everything Ares does, one line each |
| [`user/results.md`](user/results.md) | Ares beside other engines on the same machines, for the release |
| [`user/compared.md`](user/compared.md) | Ares beside the other engines: the detail and the sources behind the README's table |
| [`user/self-check.md`](user/self-check.md) | `ares --self-check`: check a machine and write a hardware report |
| [`user/draft-vocab.md`](user/draft-vocab.md) | Draft vocabularies: the ready lists and how to make your own |
| [`thanks.md`](thanks.md) | What Ares took from the engines before it |

## For developing Ares

| Document | What it is for |
| --- | --- |
| [`dev/README.md`](dev/README.md) | The index of the developer documents, the tests and their variables, the layout of the code |
| [`dev/architecture/`](dev/architecture/overview.md) | How the engine works and why, one file per topic; read it before you change code |
| [`dev/experiments/`](dev/experiments/) | Dated measurement logs and A/B results, by topic |
| [`dev/studies/`](dev/studies/) | Dated studies of other engines and of the model architectures |
| [`dev/history.md`](dev/history.md) | What was done, by date |
| [`dev/releases.md`](dev/releases.md) | How a release is made: the workflow, the binary, what to do when it fails |
| [`dev/hip-testing.md`](dev/hip-testing.md) | For someone with an AMD card: the build with ROCm, the steps in order, what a failure tells, what to send back |
| [`dev/turing-profiling.md`](dev/turing-profiling.md) | For someone with a Turing card: the build, the tests to run first, profiling, what to send back |
| [GitHub issues](https://github.com/prometheion/ares/issues) | What is open |
| [Roadmap](https://github.com/prometheion/ares/blob/docs/roadmap/ROADMAP.md) | The order of work |
