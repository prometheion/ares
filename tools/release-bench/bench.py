#!/usr/bin/env python3
"""Runs the measurements of the README's table on one machine: one setup, its engines in turn, one table.

    bench.py check   machine.json                         what is there, what is missing, does it fit
    bench.py prepare machine.json [SETUP ...]             Ares's first load of each setup (drafters, warm-up), once
    bench.py run     machine.json SETUP --out DIR         the engines of the setup in the order A B B A
             [--order ABBA] [--engines ares,strata] [--short]
    bench.py table   DIR                                  the table again, from the runs in DIR
    bench.py pack    DIR                                  DIR.zip to send back: numbers only, no names, no paths

Only Python's standard library, the repository (for tools/agent-load.py and its texts) and the engines are
needed. machine.json holds what differs between machines; machine-example.json has every key.

One run: start the server, wait until it lists its model, ask one question with a known answer, read three
prompts of about 32K tokens one at a time with 256 tokens written after each (English, code, tool output), then
tools/agent-load.py with several agents, then stop the server. A run counts only if every reply has the length
it was asked for and every turn finished. The guard stops the server when the machine's free RAM falls below
`keep_free_mib`.
"""

import argparse
import importlib.util
import itertools
import json
import os
import pathlib
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).resolve().parent

# engines: in the order A, B. work: which load. cards: a list of the machine file. model: a key of its "models".
SETUPS = {
    "35b": {"title": "Qwen4-35B-A3B Q8", "engines": ["ares", "strata"], "model": "qwen4-35b", "cards": "one_card",
            "context": 524288, "parallel": 4, "agents": 4, "turns": 3, "ram": "ram_gib", "kinds": ["english", "code"]},
    "flash": {"title": "Qwen3.8-Flash-Next IQ2_XS", "engines": ["ares", "strata"], "model": "flash-next",
              "cards": "one_card", "context": 524288, "parallel": 4, "agents": 4, "turns": 2, "ram": "ram_gib", "kinds": ["code"]},
    "27b": {"title": "Qwen3.8-27B Q4_K_S", "engines": ["ares", "llama"], "model": "qwen3.8-27b", "cards": "dense_cards",
            "context": 131072, "parallel": 4, "agents": 4, "turns": 10, "ram": "dense_ram_gib",
            "kinds": ["english", "code", "tools"]},
    "both": {"title": "Qwen4-35B-A3B Q8 and Flash-Next IQ2_XS at once", "engines": ["ares"],
             "models": ["qwen4-35b", "flash-next"], "cards": "one_card", "context": 262144, "parallel": 2,
             "agents": 2, "turns": 2, "ram": "ram_gib", "kinds": ["code"]},
    "eight": {"title": "Qwen4-35B-A3B Q8, eight agents on four slots", "engines": ["ares"],
              "model": "qwen4-35b", "cards": "one_card", "context": 524288, "parallel": 4, "agents": 8, "turns": 3,
              "ram": "ram_gib"},
}
SINGLE_CHARS = {"english": 115_600, "code": 114_700, "tools": 83_400}  # 32K tokens of these texts
SINGLE_TOKENS = 256
READY_SECONDS = 900


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def available_mib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def loadavg():
    return " ".join(open("/proc/loadavg").read().split()[:3])


def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,driver_version", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    cards = {}
    for line in out.splitlines():
        index, name, used, driver = (part.strip() for part in line.split(","))
        cards[index] = {"name": name, "used": int(used) if used.isdigit() else 0, "driver": driver}
    return cards


def tree(pid):
    children = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                parent = int(pathlib.Path(f"/proc/{entry}/stat").read_text().rpartition(")")[2].split()[1])
            except (OSError, IndexError):
                continue
            children.setdefault(parent, []).append(int(entry))
    found = [pid]
    for one in found:
        found.extend(children.get(one, []))
    return found


class Machine:
    def __init__(self, path):
        self.data = json.loads(pathlib.Path(path).read_text())
        self.work = self.path(self.data["work"])
        self.work.mkdir(parents=True, exist_ok=True)

    def path(self, text):
        return pathlib.Path(os.path.expandvars(os.path.expanduser(text)))

    def __getitem__(self, name):
        return self.data[name]

    def get(self, name, default=None):
        return self.data.get(name, default)

    def engine(self, name):
        return self.data[name]

    def extra(self, setup, engine):
        """Engine options for one setup on this machine, from "options": {"27b/llama": ["-ts", "3,2"]}.

        An engine may be named with a variant, such as llama@mtp: it has the options under that name instead."""
        return [os.path.expanduser(str(x)) for x in self.data.get("options", {}).get(f"{setup}/{engine}", [])]

    def setup(self, name):
        """The setup, with what this machine changes in it, from "setups": {"27b": {"context": 65536}}."""
        return SETUPS[name] | self.data.get("setups", {}).get(name, {})

    def model(self, name):
        return self.path(self.data["models"][name])

    def module(self):
        """tools/agent-load.py as a module: its texts are the prompts of the single request too."""
        spec = importlib.util.spec_from_file_location("agent_load", self.path(self.data["repo"]) / "tools/agent-load.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


# ---- the engines' commands ---------------------------------------------------------------------------------------


def visible(m, setup):
    return {"CUDA_VISIBLE_DEVICES": ",".join(str(c) for c in m[setup["cards"]]), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


def ares_command(m, engine, name, setup, out):
    ram = m[setup["ram"]]
    # Ares sees only the cards of the setup: it would try a drafter on a card that --devices leaves out.
    cards = ",".join(str(place) for place in range(len(m[setup["cards"]])))
    command = [str(m.path(m["ares"]["binary"])), "--host", "127.0.0.1", "--port", str(m["port"]),
               "--models-dir", str(m.work / "ares-models")]
    shared = ["--devices", cards, "--context", str(setup["context"]), "--parallel", str(setup["parallel"])]
    if "models" in setup:
        # One server, one RAM limit, a section per model; options of "both/ares" go to every model.
        extra = m.extra(name, engine)
        lines = ["[*]", f"ram = {ram}G", f"devices = {cards}", f"context = {setup['context']}",
                 f"parallel = {setup['parallel']}"]
        lines += [f"{key.lstrip('-')} = {value}" for key, value in zip(extra[::2], extra[1::2])]
        for model in setup["models"]:
            lines += ["", f"[{model}]", f"model = {m.model(model)}"]
        preset = out / "preset.ini"
        preset.write_text("\n".join(lines) + "\n")
        command += ["--models-preset", str(preset)]
    else:
        command += ["--model", str(m.model(setup["model"])), *shared, "--ram", f"{ram}G", *m.extra(name, engine)]
    # A cache folder of its own, put back before every run, so that nothing learned in one run helps a later one.
    cache = m.work / "ares-cache"
    shutil.rmtree(cache, ignore_errors=True)
    kept = m.work / "ares-cache-base"
    if kept.is_dir():
        shutil.copytree(kept, cache)
    else:
        cache.mkdir()
    return command, {"XDG_CACHE_HOME": str(cache), "RUST_LOG": "info", **visible(m, setup)}, None


def llama_command(m, engine, name, setup, out):
    ram = m[setup["ram"]]
    command = [str(m.path(m["llama"]["binary"])), "-m", str(m.model(setup["model"])), "--host", "127.0.0.1",
               "--port", str(m["port"]), "-ngl", "99", "-c", str(setup["context"]), "-np", str(setup["parallel"]), "-kvu",
               "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--cache-ram", str(ram * 1024),
               *m.extra(name, engine)]
    return command, visible(m, setup), None


def strata_command(m, engine, name, setup, out):
    s = m["strata"]
    source, python = m.path(s["source"]), str(m.path(s["python"]))
    # strata@one: one request at a time, which its documents recommend where most experts do not fit the card.
    # strata@one-nodraft: without its draft layer too.
    variant = engine.partition("@")[2].split("-")
    slots = 1 if "one" in variant else setup["parallel"]
    order = {
        "source": str(source), "model": setup["model"], "parallel": slots,
        "context_per_slot": setup["context"] // slots, "cards": m[setup["cards"]],
        "budget_gib": s["experts_ram_gib"][setup["model"]], "log": str(out / "engine.log"), "extra": m.extra(name, engine), "drafting": "off" if "nodraft" in variant else "auto",
        **{key: str(m.path(value)) for key, value in s[setup["model"]].items()},
    }
    (out / "strata-order.json").write_text(json.dumps(order, indent=1))
    subprocess.run([python, "-B", str(HERE / "strata_config.py"), str(out / "strata-order.json"), str(out / "strata.json")],
                   check=True)
    state = m.work / "strata-state"
    state.mkdir(exist_ok=True)
    command = [python, "serve/server.py", "--engine", "strata", "--config", str(out / "strata.json"), "--host", "127.0.0.1",
               "--port", str(m["port"]), "--offline", "--no-api-key"]
    environment = {"PYTHONDONTWRITEBYTECODE": "1", "DO_NOT_TRACK": "1", **{f"XDG_{kind}_HOME": str(state) for kind in
                   ("STATE", "DATA", "CONFIG", "CACHE")}}
    return command, environment, source / "terminal"


def kind(engine):
    """The engine without its variant: llama of llama@mtp."""
    return engine.partition("@")[0]


COMMANDS = {"ares": ares_command, "llama": llama_command, "strata": strata_command}
# Strata's chat route has no ignore_eos: its agents' replies get their length by banning <|im_end|> and <|endoftext|>.
# The single requests need no ban: they are asked for a long text and end by their length on every engine.
BODIES = {"strata": {"logit_bias": {"248046": -100, "248044": -100}}}


def version(m, engine):
    engine = kind(engine)
    try:
        if engine == "strata":
            packages = {key: json.loads((m.path(value["engine"]) / "engine-component.json").read_text())
                        for key, value in m["strata"].items() if isinstance(value, dict) and "engine" in value}
            return f"{m['strata']['release']} (" + ", ".join(f"{p['id']} {p['version']}" for p in packages.values()) + ")"
        done = subprocess.run([str(m.path(m[engine]["binary"])), "--version"], capture_output=True, text=True, timeout=60,
                              env={**os.environ, **m[engine].get("env", {})})
        lines = [line for line in (done.stdout + done.stderr).splitlines() if re.search(r"version|ares", line)]
        return (lines or [f"exit {done.returncode}"])[0].strip()
    except Exception as error:  # noqa: BLE001 - told in the output
        return f"not known ({type(error).__name__}: {error})"


# ---- the server --------------------------------------------------------------------------------------------------


class Server:
    def __init__(self, m, engine, name, setup, out):
        self.m, self.out, self.stopped_by_guard = m, out, False
        command, environment, cwd = COMMANDS[kind(engine)](m, engine, name, setup, out)
        self.command = command
        self.available_before = available_mib()
        self.least_available = self.available_before
        self.vram_before = vram_mib()
        self.log = open(out / "server.log", "w")
        settings = {**environment, **{k: os.path.expanduser(v) for k, v in m[kind(engine)].get("env", {}).items()}}
        self.settings = settings
        self.begun = time.monotonic()
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, cwd=cwd,
                                        env={**os.environ, **settings}, start_new_session=True)
        threading.Thread(target=self.guard, daemon=True).start()

    def guard(self):
        least = self.m["keep_free_mib"]
        while self.process.poll() is None:
            now = available_mib()
            self.least_available = min(self.least_available, now)
            if now < least and not self.stopped_by_guard:
                self.stopped_by_guard = True
                say(f"GUARD: {now} MiB of RAM available, less than {least}: the server is stopped")
                self.process.terminate()
            time.sleep(0.5)

    def url(self, path):
        return f"http://127.0.0.1:{self.m['port']}{path}"

    def models(self):
        """The ids of /v1/models, or an empty list while the server loads."""
        try:
            with urllib.request.urlopen(self.url("/v1/models"), timeout=5) as answer:
                return [entry["id"] for entry in json.load(answer).get("data") or []]
        except (OSError, ValueError, KeyError):
            return []

    def wait(self, seconds):
        while time.monotonic() - self.begun < seconds:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server ended with {self.process.returncode} while it loaded")
            found = self.models()
            if found:
                return found
            time.sleep(0.5)
        raise RuntimeError(f"the server was not ready after {seconds} s")

    def ask(self, model, text, tokens, seconds=600):
        body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(self.url("/v1/chat/completions"), json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=seconds) as answer:
            return json.load(answer)["choices"][0]["message"].get("content") or ""

    def stop(self):
        family = tree(self.process.pid)
        begun = time.monotonic()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(120)
            except subprocess.TimeoutExpired:
                say("the server did not stop within 120 s: killed")
                self.process.kill()
                self.process.wait()
        for pid in family[1:]:
            try:
                os.kill(pid, signal.SIGKILL)
                say(f"a child of the server was still there: {pid} killed")
            except ProcessLookupError:
                pass
        self.log.close()
        return time.monotonic() - begun


# ---- the work ----------------------------------------------------------------------------------------------------


def single_prompts(module, tag, short):
    """Three long prompts of about the same size: English documents, Rust sources, output of tools."""
    lanes = {"english": module.pieces(sorted(module.REPO.glob("docs/dev/**/*.md")), 7000),
             "code": module.pieces(sorted(module.REPO.glob("crates/*/src/**/*.rs")), 7000),
             "tools": module.tool_pieces(0, 7000)}
    for number, (text_of, texts) in enumerate(lanes.items()):
        chars = SINGLE_CHARS[text_of] // (8 if short else 1)
        joined = "\n\n".join(itertools.islice(texts, chars // 7000 + 2))[:chars]
        yield text_of, (f"Run {tag}{number}.\n\n{joined}\n\nExplain in detail, in at least 800 words of plain English prose, "
                     "what the text above is about, part by part.")


def single(module, m, model, tag, kinds, short):
    """One request at a time: tokens a second of the prompt (until the first token) and of the reply after it."""
    server = module.Server(f"http://127.0.0.1:{m['port']}", 900, model)
    results = []
    for text_of, text in single_prompts(module, tag, short):
        if text_of not in kinds:
            continue
        begun = time.monotonic()
        record = server.stream([{"role": "user", "content": text}], SINGLE_TOKENS, {"ignore_eos": None}, begun)
        if "error" in record:
            raise RuntimeError(f"the single request ({text_of}) failed: {record['error']}")
        parts = record["text"]
        first = parts[0][0] - record["sent"]
        each = record["written"] / sum(chars for _, chars in parts)
        later = sum(chars for _, chars in parts[1:]) * each
        result = {"kind": text_of, "prompt_tokens": record["prompt"], "cached": record["cached"] or 0, "first_token": first,
                  "prompt_rate": (record["prompt"] - (record["cached"] or 0)) / first, "written": record["written"],
                  "decode_rate": later / (parts[-1][0] - parts[0][0]), "whole": record["written"] == SINGLE_TOKENS,
                  "timings": record["timings"]}
        results.append(result)
        say(f"  one request, {text_of}: {result['prompt_tokens']} tokens read at {result['prompt_rate']:.0f}/s, "
            f"{result['written']} written at {result['decode_rate']:.1f}/s" + ("" if result["whole"] else "  NOT THE WHOLE LENGTH"))
    return results


def agents(m, setup, engine, server, models, tag, out, short):
    """tools/agent-load.py: one process a model, at the same time."""
    turns = 2 if short else setup["turns"]
    running = []
    for model in models:
        target = out / (f"agents-{model}.json" if len(models) > 1 else "agents.json")
        command = [sys.executable, str(m.path(m["repo"]) / "tools/agent-load.py"), "--url", server.url(""), "--model", model,
                   "--agents", str(setup["agents"]), "--turns", str(turns), "--tag", tag, "--warm", "--pid",
                   str(server.process.pid), "--available-before", str(server.available_before * 1024), "--json", str(target)]
        if kind(engine) in BODIES and "nobias" not in engine:
            command += ["--body", json.dumps(BODIES[kind(engine)])]
        text = open(target.with_suffix(".txt"), "w")
        running.append((model, target, text, subprocess.Popen(command, stdout=text, stderr=subprocess.STDOUT)))
    results = {}
    try:
        codes = [process.wait() for _, _, _, process in running]
    finally:
        for _, _, text, process in running:
            process.kill()
            text.close()
    for code, (model, target, _, _) in zip(codes, running):
        if not target.is_file():
            raise RuntimeError(f"agent-load.py for {model} gave no result (exit {code}): "
                               + target.with_suffix(".txt").read_text()[-400:])
        results[model] = json.loads(target.read_text())
    return results


def one_run(m, name, engine, tag, out, short, parts=("single", "agents"), first_load=False):
    setup = m.setup(name)
    module = m.module()
    out.mkdir(parents=True, exist_ok=True)
    for check in m.get("precheck", []):
        said = subprocess.run(check, capture_output=True, text=True).stdout.strip()
        if said != "0":
            raise SystemExit(f"{' '.join(check)} says {said}, not 0: nothing is run")
    meta = {"machine": m["name"], "setup": name, "engine": engine, "version": version(m, engine), "tag": tag,
            "title": setup["title"], "short": short, "parts": parts, "date": time.strftime("%Y-%m-%d %H:%M"), "load_before": loadavg(), "problems": [],
            "kernel": os.uname().release, "ram_gib": m[setup["ram"]]}
    say(f"{out.name}: {meta['version']}, load {meta['load_before']}, {available_mib()} MiB of RAM available")
    server = Server(m, engine, name, setup, out)
    meta["command"] = " ".join(server.command)
    meta["environment"] = server.settings
    try:
        ids = server.wait(3600 if first_load else READY_SECONDS)
        models = [i for i in setup["models"]] if "models" in setup else ids[:1]
        for model in models:
            answer = server.ask(model, "What is 17 times 23? Answer with the number, then explain in one sentence what a "
                                       "mutex is.", 120, 3600)
            if "391" not in answer:
                meta["problems"].append(f"{model} answered wrongly: {answer[:200]!r}")
        meta["ready_seconds"] = time.monotonic() - server.begun
        say(f"  ready after {meta['ready_seconds']:.0f} s, {available_mib()} MiB available")
        if first_load:
            # No work of the runs: the usage profile of the experts comes from Ares's own warm-up alone.
            return meta
        if "single" in parts and setup.get("kinds"):
            meta["single"] = {model: single(module, m, model, tag, setup["kinds"], short) for model in models}
            for results in meta["single"].values():
                meta["problems"] += [f"single {r['kind']}: {r['written']} of {SINGLE_TOKENS} tokens" for r in results
                                     if not r["whole"]]
        loads = agents(m, setup, engine, server, models, tag, out, short) if "agents" in parts else {}
        meta["agents"] = {}
        for model, load in loads.items():
            summary = load["summary"]
            meta["agents"][model] = {"summary": summary, "memory": load["memory"], "work": load["setup"]["work"]}
            if summary["turns_finished"] != summary["turns_planned"]:
                meta["problems"].append(f"{model}: {summary['turns_finished']} of {summary['turns_planned']} turns: "
                                        + "; ".join(f["error"] for f in summary["failed"])[:300])
            if summary["other_length"]:
                meta["problems"].append(f"{model}: {len(summary['other_length'])} replies of another length")
    except (RuntimeError, OSError, ValueError, KeyError, ZeroDivisionError) as error:
        meta["problems"].append(f"{type(error).__name__}: {error}")
    except KeyboardInterrupt:
        meta["problems"].append("stopped before the end")
        raise
    finally:
        if server.stopped_by_guard:
            meta["problems"].append(f"the guard stopped the server: less than {m['keep_free_mib']} MiB of RAM were left")
        meta["stop_seconds"] = server.stop()
        meta.update(load_after=loadavg(), available_before_mib=server.available_before,
                    least_available_mib=server.least_available, vram_before=server.vram_before)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if first_load:
        return meta
    if meta["problems"]:
        say(f"  {out.name} DOES NOT COUNT: " + " | ".join(meta["problems"]))
        print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-8:]))
    else:
        rates = [load["summary"] for load in meta["agents"].values()]
        say(f"  {out.name}: " + ", ".join(f"{r['turns_a_minute']:.2f} turns a minute, {r['tokens_a_second']:.1f} tokens/s" for r in rates))
    return meta


# ---- the table ---------------------------------------------------------------------------------------------------


def numbers(meta):
    """What one run says, a row for each model it served."""
    rows = {}
    for model in {**meta.get("single", {}), **meta.get("agents", {})}:
        single_ones = meta.get("single", {}).get(model, [])
        row = rows[model] = {key: None for key, _, _ in COLUMNS}
        if single_ones:
            row["prompt"] = statistics.mean(r["prompt_rate"] for r in single_ones)
            row["decode"] = statistics.mean(r["decode_rate"] for r in single_ones)
        if model not in meta.get("agents", {}):
            continue
        summary, memory = meta["agents"][model]["summary"], meta["agents"][model]["memory"]
        ram = memory["ram"] or {"peak": {"held": 0}, "with_files_peak": 0}
        row |= {
            "turns": summary.get("turns_a_minute"), "tokens": summary.get("tokens_a_second"),
            "first": summary.get("first_token_median"),
            "vram": sum(max(0, card["peak_mib"] - meta["vram_before"].get(index, {}).get("used", 0))
                        for index, card in memory["vram"].items()) / 1024,
            "ram": ram["peak"]["held"] / 2**30, "files": ram["with_files_peak"] / 2**30,
        }
    return rows


COLUMNS = [("prompt", "Prompt, 1 (tok/s)", 0), ("decode", "Decode, 1 (tok/s)", 1), ("turns", "agents, turns a minute", 2),
           ("tokens", "agents, tokens a second", 1), ("first", "first token, median (s)", 2), ("vram", "VRAM (GiB)", 1),
           ("ram", "RAM held (GiB)", 1), ("files", "with mapped files (GiB)", 1)]


def table(folder):
    runs = [json.loads(path.read_text()) | {"run": path.parent.name} for path in sorted(folder.glob("*/meta.json"))]
    runs = [run for run in runs if not run["run"].startswith("prepare")]
    lines = [f"# {folder.name}", "", "Means of the runs that count; each run's own number in brackets.", "",
             "| Setup | Engine | " + " | ".join(title for _, title, _ in COLUMNS) + " | Runs |",
             "| --- | --- |" + " ---: |" * len(COLUMNS) + " ---: |"]
    grouped, titles = {}, {}
    for run in runs:
        titles[run["setup"]] = run.get("title") or SETUPS[run["setup"]]["title"]
        for model, row in numbers(run).items():
            grouped.setdefault((run["setup"], model if "models" in SETUPS[run["setup"]] else "", run["engine"]), []).append(
                None if run["problems"] else row)
    for (setup, model, engine), rows in grouped.items():
        good = [row for row in rows if row]
        cells = []
        for key, _, digits in COLUMNS:
            values = [row[key] for row in good if row[key] is not None]
            cells.append(f"{statistics.mean(values):.{digits}f} ({', '.join(f'{v:.{digits}f}' for v in values)})" if values else "–")
        lines.append(f"| {titles[setup]}{', ' + model if model else ''} | {engine} | " + " | ".join(cells)
                     + f" | {len(good)} of {len(rows)} |")
    lines += ["", "| Run | Version | Ready (s) | Load before, after | Least RAM available (MiB) | Problems |",
              "| --- | --- | ---: | --- | ---: | --- |"]
    for run in runs:
        lines.append(f"| {run['run']} | {run['version']} | {run.get('ready_seconds', 0):.0f} | {run['load_before']}, {run['load_after']} | "
                     f"{run['least_available_mib']} | {'; '.join(run['problems']) or 'none'} |")
    text = "\n".join(lines) + "\n"
    (folder / "table.md").write_text(text)
    return text


# ---- the commands ------------------------------------------------------------------------------------------------


def check(m):
    fine = True

    def tell(good, text):
        nonlocal fine
        fine = fine and good
        print(("ok      " if good else "MISSING ") + text)

    tell((m.path(m["repo"]) / "tools/agent-load.py").is_file(), "the repository (tools/agent-load.py)")
    for name in m["models"]:
        path = m.model(name)
        parts = [path] if "-00001-of-" not in path.name else [
            path.with_name(path.name.replace("-00001-of-", f"-{part:05}-of-"))
            for part in range(1, int(path.stem.rsplit("-", 1)[1]) + 1)]
        size = sum(part.stat().st_size for part in parts if part.is_file())
        tell(all(part.is_file() for part in parts), f"model {name}: {size / 2**30:.1f} GiB in {len(parts)} file(s)")
    for engine in ("ares", "llama"):
        there = m.path(m[engine]["binary"]).is_file()
        tell(there, f"{engine}: {version(m, engine) if there else m[engine]['binary']}")
    strata = m["strata"]
    tell((m.path(strata["source"]) / "terminal/serve/server.py").is_file(), f"Strata's source {strata['release']}")
    tell(m.path(strata["python"]).is_file(), "Strata's Python")
    for model in ("qwen4-35b", "flash-next"):
        for key, value in strata[model].items():
            tell(m.path(value).exists(), f"Strata, {model}: {key}")
    print(f"        Strata: {version(m, 'strata')}")
    for index, card in vram_mib().items():
        print(f"        card {index}: {card['name']}, {card['used']} MiB in use, driver {card['driver']}")
    need = m["ram_gib"] * 1024 + 1500 + m["keep_free_mib"]
    tell(available_mib() >= need, f"RAM: {available_mib()} MiB available, about {need} needed for ram_gib {m['ram_gib']}")
    print(f"        load {loadavg()}, {shutil.disk_usage(m.work).free / 2**30:.0f} GiB free for {m.work}")
    return fine


def prepare(m, names):
    """Ares measures its drafters at a model's first load, and its warm-up learns which experts are used. Both are kept.

    What a first load leaves open is measured again at the next start, so each setup is loaded until a load measures
    no drafter any more. Stopped in between, it goes on where it was."""
    for name in names:
        for load in range(1, 5):
            out = m.work / "prepare" / name
            meta = one_run(m, name, "ares", "90000000", out, True, first_load=True)
            if meta["problems"]:
                raise SystemExit(f"{name}: " + " | ".join(meta["problems"]) + f"\nsee {out}/server.log")
            kept = m.work / "ares-cache-base"
            shutil.rmtree(kept, ignore_errors=True)
            shutil.copytree(m.work / "ares-cache", kept)
            log = (out / "server.log").read_text(errors="replace")
            for line in re.findall(r"drafters: the model drafts with [^(;]*", log):
                say(f"  {line.strip()}")
            if 'event="load_step"' not in log:
                break
        say(f"{name}: prepared in {load} load{'s' if load > 1 else ''}")


def pack(folder):
    """Numbers only: no server logs, no texts, no folders of the machine, no user or host name."""
    home, host = str(pathlib.Path.home()), os.uname().nodename
    user = pathlib.Path.home().name

    def clean(text):
        text = re.sub(r"(?<![\w.])/(?:[^\s\"'/,;:]+/)+", "", text.replace(home, "~").replace("~/", "/home/x/"))
        for name, stands in ((host, "HOST"), (user, "USER")):
            text = re.sub(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", stands, text)
        return text

    target = folder.with_suffix(".zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("table.md", clean(table(folder)))
        for path in sorted(folder.glob("*/meta.json")):
            archive.writestr(f"{path.parent.name}/meta.json", clean(path.read_text()))
        for path in sorted(folder.glob("*/agents*.json")):
            load = json.loads(path.read_text())
            for request in load["requests"]:
                request.pop("content", None)
                request.pop("thinking", None)
            archive.writestr(f"{path.parent.name}/{path.name}", clean(json.dumps(load)))
    print(f"{target}: {target.stat().st_size // 1024} KiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "prepare", "run", "table", "pack"))
    parser.add_argument("where", type=pathlib.Path, help="machine.json, or the folder of runs")
    parser.add_argument("setups", nargs="*", metavar="SETUP", help=", ".join(SETUPS))
    parser.add_argument("--out", type=pathlib.Path, help="the folder of the runs; several calls may share one")
    parser.add_argument("--order", default="ABBA", help="A is the setup's first engine, B the second")
    parser.add_argument("--engines", help="other engines for A and B, such as ares,ares")
    parser.add_argument("--part", choices=("single", "agents"), help="only this half of the work, where a run is long")
    parser.add_argument("--short", action="store_true", help="2 turns an agent and prompts of 4K: a trial, no numbers")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if args.what == "table":
        print(table(args.where.resolve()))
        return 0
    if args.what == "pack":
        pack(args.where.resolve())
        return 0
    m = Machine(args.where)
    unknown = [name for name in args.setups if name not in SETUPS]
    if unknown:
        parser.error(f"no setup {unknown[0]}: {', '.join(SETUPS)}")
    if args.what == "check":
        return 0 if check(m) else 1
    if args.what == "prepare":
        prepare(m, args.setups or [name for name in SETUPS if name != "eight"])
        return 0
    if not args.setups or not args.out:
        parser.error("run needs a SETUP and --out")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name in args.setups:
        engines = args.engines.split(",") if args.engines else m.setup(name)["engines"]
        # A setup of one engine is run once for each A.
        order = [letter for letter in args.order.upper() if "AB".index(letter) < len(engines)]
        for letter in order:
            engine = engines["AB".index(letter)]
            half = f"-{args.part}" if args.part else ""
            number = 1 + len(list(args.out.glob(f"{name}-*-{engine}{half}")))
            # The first run of every engine sends the same texts, and so does the second.
            tag = f"{5000 + list(SETUPS).index(name)}{number:04}"
            total = 1 + len([p for p in args.out.glob(f"{name}-*") if p.is_dir()])
            meta = one_run(m, name, engine, tag, args.out / f"{name}-{total}-{engine}{half}", args.short,
                           (args.part,) if args.part else ("single", "agents"))
            bad += bool(meta["problems"])
            time.sleep(3)
    print(table(args.out.resolve()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
