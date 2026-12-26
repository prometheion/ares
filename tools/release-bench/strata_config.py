"""strata_config.py ORDER.json OUT.json: a run config for Strata's server, run with Strata's own Python.

Strata's setup writes such a file for the models it offers. The engine arguments come from Strata's own functions where
it has them (Qwen4) and are those its setup writes for Swift Flash-Next IQ2_XS otherwise. Ours are only: the paths,
the context a slot, the number of slots, and the RAM for experts (--resident-budget-gib, Strata's option for a PC
whose RAM does not hold all of them). --kv-resident is left out: then the engine itself weighs how much of the context
stays in VRAM and pins the rest in RAM only as conversations grow into it.
"""

import json
import pathlib
import sys

order = json.loads(pathlib.Path(sys.argv[1]).read_text())
terminal = pathlib.Path(order["source"]) / "terminal"
sys.path.insert(0, str(terminal))
sys.dont_write_bytecode = True

from strata_control import qwen4_family as q4  # noqa: E402

slot, slots = int(order["context_per_slot"]), int(order["parallel"])
model, pack = pathlib.Path(order["gguf"]), pathlib.Path(order["pack"])
environment = {}

if order["model"] == "qwen4-35b":
    arguments = q4.gguf_engine_args(order["trunk"], order["table"], pack=pack, profile=terminal / "data/qwen4_strp_ranks.bin",
                                    mtp_rt=None, ctx=slot, vram_gb=None, ram_gb=None, backend="cuda")
    # What Strata's server sets by itself for an installed package of this kind; ours is an unpacked folder.
    environment = {"STRATA_KQP_PARALLEL": "1", "STRATA_KQP_CUDA": "1"}
    more = {"arch": q4.ARCH, q4.MTP_CONFIG_KEY: order["mtp"]}
else:
    arguments = ["--pack", str(pack), "--native", str(model), "--ple-gguf", str(model),
                 "--expert-profile", str(terminal / "data/expert-profile.bin"), "--expert-cache", "auto", "--prefill", "auto", "--spec", "4",
                 "--spec-min-p", "0.5", "--mtp", order["mtp"], "--max-context", str(slot), "--kv", "int8"]
    # The engine pins the context in RAM as it grows by itself for Qwen4; here its option asks for it.
    environment = {"STRATA_KV_HOST_LAZY": "1"}
    more = {}
if order["budget_gib"]:
    arguments += ["--resident-budget-gib", str(order["budget_gib"])]

config = {
    "exe": str(pathlib.Path(order["engine"]) / "strata"), "args": arguments, "cwd": order["source"],
    "tokenizer": str(pack / "tokenizer"), "model_name": model.name.split("-00001-of-")[0].lower(), "log": order["log"],
    "gpu": order["cards"], "backend": "cuda", "parallel": slots, "lib_dirs": [order["engine"]], "env": environment, **more,
}
if order["drafting"] == "off":
    # Qwen4's draft layer is a key of the config, Flash-Next's an argument.
    config.pop(q4.MTP_CONFIG_KEY, None)
    config["drafting"] = "off"
if order["extra"]:
    config["user_args"] = order["extra"]
pathlib.Path(sys.argv[2]).write_text(json.dumps(config, indent=1))
print(" ".join(arguments))
