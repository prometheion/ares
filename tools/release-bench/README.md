# The measurements of Ares 0.1.0 on your machine

It compares Ares with Strata 0.2.44 and llama.cpp b13712 on the same work: one long prompt at a time, then four
coding agents at once. It needs Linux, Python 3.11 or newer, an NVIDIA driver from 580.65 on, the Ares repository and
about 200 GB of free disk. The runner, the engines and the models stay in `~/ares-bench`.

**1. Ares and this folder** (COMMIT is named in issue #314; step 2 can be done before it is known)

```sh
git clone https://github.com/prometheion/ares ~/ares; cd ~/ares
mkdir -p ~/ares-bench && git archive origin/tools/release-bench tools/release-bench | tar x -C ~/ares-bench && mv ~/ares-bench/tools/release-bench ~/ares-bench/kit
git checkout COMMIT && cargo build --release
```

**2. The models and engines** (146 GB: 3.5 hours at 100 Mbit/s; then about 10 minutes to write Strata's 38 GB copy of the 35B)

```sh
hf download ukisai/Swift-Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir ~/ares-bench/models
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-IQ3_XXS.gguf --local-dir ~/ares-bench/models
cd ~/ares-bench/kit && ./get-engines.sh ~/ares-bench/engines ~/ares-bench/models/Q8_0/*Q8_0-00001-of-00002.gguf
cd ~/ares-bench/engines/Strata-0.2.44 && ./setup.sh --family swift --model IQ2_XS --data-dir ~/ares-bench/strata-data --yes --no-start
```

**3. Your machine's file.** `cp machine-example.json machine.json` and look at `ram_gib` (what Ares may hold, 37 GiB = 40 GB),
`experts_ram_gib` (Strata's experts in RAM; set so that both engines hold about the same) and the paths. Then:

```sh
cd ~/ares-bench/kit
python3 bench.py check machine.json        # every line should say ok
python3 bench.py prepare machine.json      # Ares's first loads, once: about 45 minutes, it fetches 5 GB of drafters
```

**4. The runs.** Close the browser, games and other programs that use the GPU. The order is Ares, Strata, Strata, Ares.

```sh
python3 bench.py run machine.json 35b flash --engines strata@auto,strata@one-auto --order AB --part agents --out ~/ares-bench/choice   # 30 minutes
python3 bench.py run machine.json 35b flash 27b both eight --out ~/ares-bench/results                                       # 1.5 to 2 hours
```

The first line tells which way Strata is faster on your card: four slots (`strata@auto`) or one (`strata@one-auto`, what its
documents recommend for cards of 12 and 16 GB). `machine.json` says one. Where four finish more turns a minute, take `one-` out of
the engine's name there (`strata@auto` for `35b`, `strata` for `flash`) before the second line.

It can be stopped with Ctrl-C and goes on with what you name (`run machine.json 27b both eight --out ~/ares-bench/results`).
`--short` tries a setup in a few minutes; give it another `--out`. A run that says DOES NOT COUNT is left out of the table:
run it again, with `--order B` for the second engine alone. If the RAM runs low, the runner stops the engine by itself
(`keep_free_mib`).

**5. What to send back**

```sh
python3 bench.py pack ~/ares-bench/results; python3 bench.py pack ~/ares-bench/choice      # two .zip files beside the folders
```

Only those two, some 100 KB. In it are the table, and for each run the numbers, the versions, the commands, the names of the
cards, the kernel and driver versions and the load of the machine. The runner takes out folder names, your user name and the
name of the machine, the engines' logs and the replies; the prompts are texts of the Ares repository. Nothing is sent by
itself. You can look into the zip before you send it.
