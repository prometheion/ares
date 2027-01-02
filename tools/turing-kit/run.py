#!/usr/bin/env python3
"""Checks and times every kernel Ares runs on a Turing card (RTX 20, GTX 16), in one run.

    python3 tools/turing-kit/run.py --plan               what it would do, how long that takes
    python3 tools/turing-kit/run.py --short              about 10 minutes after the build
    python3 tools/turing-kit/run.py --model FILE.gguf    everything
    python3 tools/turing-kit/run.py benches pack         these stages only

The stages, in order: facts, build, correct, benches, model, strata, pack. A run that was stopped
goes on where it was: what is done for these sources is not run again (--again NAME runs one anew).
A test or a bench that fails is kept with its output, and the run goes on.

It needs no root, writes only into --out and cargo's target folder, downloads no model and sends
nothing. The last stage writes one zip without names, folders or serial numbers of the machine.
Only Python's standard library is needed. What to do with the result: docs/dev/turing-profiling.md.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import table  # noqa: E402 - beside this file

STAGES = ("facts", "build", "correct", "benches", "model", "strata", "pack")

# The suites of ares-cuda in the order each leans on the ones before; the others of the checkout follow.
CUDA_SUITES = ["gpu", "prefill", "layout", "mmvq", "mmvq_two", "layers", "attention", "experts", "expert_rows", "q4",
               "sampler", "tower", "mesh_merge", "far_blocks", "dflash", "lora", "fault"]
NOT_TURING = {"hip_kernels": "AMD cards only", "picked_attention_bench": "class 8.6 on only", "fp4": "class 12.0 only", "fp4_bench": "class 12.0 only"}
# The suites of ares-model that run kernels on made-up models.
MODEL_SUITES = ["qwen35_device", "layers_gpu", "qwen35_windows", "qwen35_layout", "qwen35_device_types", "qwen35_device_runtime", "qwen35_embedding", "qwen35_images", "qwen35_lora",
                "qwen35_mtp_device", "qwen35_prefix", "qwen35_prefix_part", "qwen35_prefix_mtp", "qwen35_failure", "muse_glimmer", "muse_glimmer_vision_device", "qwen4_dense",
                "qwen4_dense_mtp", "qwen4exp_gpu", "qwen4exp_device", "qwen4exp_runtime", "qwen4exp_prefix", "lora_reference",
                "dense_pipeline", "mixture_pipeline", "described_runtime", "nemochonk_mtp", "nemochonk_images", "nemochonk_vision_device"]
OTHER_SUITES = {
    "dflash": "needs a real drafter file; the suite dflash of ares-cuda tests its kernels",
    "qwen3vl_device": "needs a real projector file; the suite tower of ares-cuda tests its kernels",
    "qwen35_mtp_runtime": "needs two cards",
    "mixture_repeat": "needs two cards",
    "qwen35_decisions": "how the engine serves requests, on kernels the other suites test",
    "qwen35_wire": "how the engine serves requests, on kernels the other suites test",
}
# These need a real model, named by the variable (docs/dev/README.md, "Tests").
REAL_SUITES = {"qwen4exp_real": ("ARES_TEST_QWEN4_35B", "ARES_TEST_FLASH_NEXT")}
SHORT_SUITES = ["gpu", "prefill", "mmvq", "layers", "attention", "q4"]

# Name, example, arguments of the whole run, arguments of --short (None: not in it).
# An option the checkout's example does not have is left out with its value, and the output says so.
BENCHES = [
    ("few-rows", "few_rows_bench", "--rows 1,2,3,4,8,16 all:17408x5120",
     "--rows 1,4,8 q4_K:17408x5120 q6_K:17408x5120 q8_0:17408x5120 q3_K:17408x5120 iq2_xxs:17408x5120 iq4_xs:17408x5120"),
    ("few-rows-small", "few_rows_bench", "--rows 1,4,8 --pool-mib 512 q4_K:2048x2048 q8_0:2048x2048 q8_0:512x2048", "--rows 1 --pool-mib 512 q4_K:2048x2048 q8_0:2048x2048"),
    ("prefill", "prefill_bench", "--rows 16,512,1024 --decode-rows 0 --paths int8,f16,f16flush,layout",
     "--rows 512,1024 --types q4_K,q6_K,q8_0,q3_K,iq2_xxs,iq4_xs --decode-rows 0 --paths int8,f16,f16flush,layout"),
    ("attention", "attention_bench", "--windows 1,8,16", "--pairs q8/q8 --hist 4096,32768 --rows 1,4 --seqs 1 --prompt 1024 --windows 8"),
    ("attention-flash-next", "attention_bench", "--kv 2 --g 12 --pairs q8/q8 --windows 1,8", "--kv 2 --g 12 --pairs q8/q8 --hist 32768 --rows 1 --seqs 1 --prompt 1024"),
    ("attention-sliding", "sliding_bench", "", None),
    ("attention-from-ram", "far_attention_bench", "", None),
    ("layers", "layers_bench", "0 all", "0 all"),
    ("mixer-flash-next", "mixer_read_bench", "--shape 4x2560x320", "--shape 4x2560x320 --rows 1,4 --pool-mib 512 q8_0 bf16"),
    ("mixer-35b", "mixer_read_bench", "--shape 4x2048x256", "--shape 4x2048x256 --rows 1,4 --pool-mib 512 q8_0 bf16"),
    ("mixer-35b-f32-inject", "mixer_read_bench", "--shape 4x2048x256 --inject f32", None),
    ("mixer-prompt", "mixer_read_bench", "--shape 4x2048x256 --prompt 64,512", "--shape 4x2048x256 --prompt 512 q8_0 bf16"),
    ("selection", "qsa_select_bench", "", "--cells 131072 --rows 1,4"),
    ("selection-dense", "qsa_select_bench", "--shape 16x256", None),
    ("two-products", "two_bench", "", "--rows 1"),
    ("experts", "expert_types_bench", "0", "0"),
    ("sampler", "sampler_steps", "", "--rows 1"),
    ("upload", "upload_bench", "", "--mib 512"),
]
# Without one of these options in the checkout the bench would only repeat another line of the list.
NEEDS_OPTION = {"mixer-prompt": "--prompt"}
OTHER_BENCHES = {
    "linkbench": "needs two cards",
    "expert_layer_bench": "in the stage model, with Flash-Next",
    "expert_rows_bench": "needs recorded routes; the bench experts times these kernels with made-up ones",
    "weight_pass": "in the stage model, with a dense model",
}

# Files that fit a card of 11 GB, for the user to fetch: name, GiB, where the experts go, repository.
MODELS = [
    ("Qwen3.8-27B-UD-IQ2_XXS.gguf", 6.7, "dense: whole in VRAM", "unsloth/Qwen3.8-27B-GGUF"),
    ("Qwen4-35B-A3B-UD-IQ2_XXS (two files)", 21.8, "experts in RAM: 32 GB of RAM", "unsloth/Qwen4-35B-A3B-GGUF"),
    ("Qwen4-35B-A3B-UD-Q4_K_XL (two files)", 33.8, "experts in RAM: 48 GB of RAM", "unsloth/Qwen4-35B-A3B-GGUF"),
    ("Qwen3.8-Flash-Next-UD-IQ2_XS (three files)", 70, "experts in RAM and on the drive", "unsloth/Qwen3.8-Flash-Next-GGUF"),
]

SERVER_BUILD = ("build", "--release", "-p", "ares-server", "--bin", "ares")
STEP_LIMIT = 1800  # seconds after which a test or a bench is stopped: a kernel that never ends


class Stop(Exception):
    """What ends the run, in words for the user."""


def say(text=""):
    print(f"{time.strftime('%H:%M:%S')} {text}" if text else "", flush=True)


def minutes(seconds):
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def output_of(*command, seconds=60):
    """What a command says, or None where it is not there or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=seconds, check=True)
        return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def tool(name, *places):
    found = shutil.which(name)
    if found:
        return found
    for place in places:
        if (pathlib.Path(place) / name).is_file():
            return str(pathlib.Path(place) / name)
    return None


def cuda_places():
    roots = [os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME"), "/opt/cuda", "/usr/local/cuda"]
    return [f"{root}/bin" for root in roots if root]


# ---- the card ------------------------------------------------------------------------------------------------------


def query(fields, card=None):
    command = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    text = output_of(*command, *(["-i", str(card)] if card is not None else []))
    return [dict(zip(fields, (value.strip() for value in line.split(",")))) for line in (text or "").splitlines()]


class Sampler(threading.Thread):
    """The clocks, the temperature and the link of the card once a second, in a file beside a step's output."""

    FIELDS = ["clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "pcie.link.gen.current", "pcie.link.width.current",
              "utilization.gpu", "memory.used"]

    def __init__(self, card, path):
        super().__init__(daemon=True)
        self.card, self.path, self.ended = card, path, threading.Event()

    def run(self):
        with open(self.path, "w") as out:
            out.write(",".join(self.FIELDS) + "\n")
            while not self.ended.wait(1):
                for row in query(self.FIELDS, self.card):
                    out.write(",".join(row.values()) + "\n")

    def stop(self):
        self.ended.set()
        self.join(10)


# ---- one run of the kit --------------------------------------------------------------------------------------------


class Kit:
    def __init__(self, args):
        self.args = args
        self.target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR") or REPO / "target").resolve()
        self.out = (args.out or self.target / "turing-kit").resolve()
        self.commit = output_of("git", "-C", str(REPO), "rev-parse", "HEAD") or "unknown"
        self.changed = output_of("git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no") or ""
        # What was done holds as long as the engine's sources are the same, whatever else a commit changes.
        sources = [output_of("git", "-C", str(REPO), "rev-parse", "HEAD:crates", "HEAD:Cargo.lock", "HEAD:Cargo.toml"),
                   output_of("git", "-C", str(REPO), "diff", "HEAD", "--", "crates", "Cargo.lock", "Cargo.toml")]
        self.state = f"{hashlib.sha256(repr(sources).encode()).hexdigest()[:16]}-{args.test_build or 75}"
        self.archs = args.test_build or "75"
        self.child = None
        self.server = None  # The program and the log file of the server that was started last.
        cards = query(["index", "name", "compute_cap"])
        if not cards:
            raise Stop("nvidia-smi names no card: the NVIDIA driver does not answer")
        fitting = [c for c in cards if c["compute_cap"].replace(".", "") in self.archs.split(",")]
        if args.card is not None:
            fitting = [c for c in fitting if c["index"] == str(args.card)]
        if not fitting:
            raise Stop(f"no card of class {self.archs} (Turing is 7.5) among: "
                       + ", ".join(f"{c['index']}: {c['name']} ({c['compute_cap']})" for c in cards))
        self.card = fitting[0]
        self.env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": self.card["index"],
                    "ARES_CUDA_ARCHS": self.archs}
        if args.test_build:
            self.env["ARES_CUDA_TURING_PATHS"] = "1"
        else:
            self.env.pop("ARES_CUDA_TURING_PATHS", None)
        self.failed = 0

    # -- steps ----------------------------------------------------------------------------------------------------

    def folder(self, stage):
        path = self.out / stage
        path.mkdir(parents=True, exist_ok=True)
        return path

    def key(self, command):
        return hashlib.sha256(json.dumps([self.state, *map(str, command)]).encode()).hexdigest()[:16]

    def record(self, stage, name):
        try:
            return json.loads((self.out / stage / f"{name}.json").read_text())
        except (OSError, ValueError):
            return None

    def done(self, stage, name, command):
        found = self.record(stage, name)
        return found if found and found["key"] == self.key(command) and name not in self.args.again else None

    def write(self, stage, name, command, **facts):
        record = {"key": self.key(command), "commit": self.commit, "command": " ".join(map(str, command)), "short": self.args.short, **facts}
        (self.folder(stage) / f"{name}.json").write_text(json.dumps(record, indent=1))
        return record

    def step(self, stage, name, command, *, cwd=REPO, env=None, limit=STEP_LIMIT, note="", sample=False, stdout=None):
        """Runs a command once: its output goes into <stage>/<name>.txt, what came of it into <name>.json."""
        found = self.done(stage, name, command)
        if found:
            say(f"  {name}: done before ({found['said']})")
            return found
        path = self.folder(stage) / f"{name}.txt"
        sampler = Sampler(self.card["index"], path.with_suffix(".clocks.csv")) if sample else None
        begun, why = time.monotonic(), ""
        with open(path, "w") as log:
            if note:
                log.write(note + "\n")
                log.flush()
            try:
                self.child = subprocess.Popen(list(map(str, command)), cwd=cwd, env={**self.env, **(env or {})}, stdin=subprocess.DEVNULL,
                                              stdout=stdout or log, stderr=log if stdout else subprocess.STDOUT, start_new_session=True)
            except OSError as error:
                code, why = 127, f"does not start: {error.strerror}"
                log.write(f"{command[0]}: {error}\n")
            if sampler:
                sampler.start()
            try:
                if self.child:
                    code = self.child.wait(limit)
            except subprocess.TimeoutExpired:
                why = f"stopped after {minutes(limit)}"
                self.kill()
                code = -1
            finally:
                self.kill()
                if sampler:
                    sampler.stop()
        seconds = time.monotonic() - begun
        if code < 0 and not why:
            why = f"ended by {signal.Signals(-code).name}"
        said = "ok" if code == 0 else why or f"exit {code}"
        record = self.write(stage, name, command, code=code, seconds=round(seconds, 1), said=said, load=os.getloadavg()[0])
        say(f"  {name}: {said}, {minutes(seconds)}")
        if code:
            self.failed += 1
        return record

    def left(self):
        """The processes of the last server that still run. nsys starts it outside the child's group."""
        found = []
        for entry in pathlib.Path("/proc").iterdir() if self.server else ():
            if entry.name.isdigit():
                try:
                    words = (entry / "cmdline").read_bytes().split(b"\0")
                    if os.readlink(entry / "exe") == self.server[0] and self.server[1].encode() in words:
                        found.append(int(entry.name))
                except OSError:
                    continue
        return found

    def server_gone(self, seconds=60):
        """Waits until the last server has ended and its port is free; one that does not end in time is killed by its PID."""
        for limit in (seconds, 20):
            until = time.monotonic() + limit
            while time.monotonic() < until:
                if not self.left() and not port_taken(self.args.port):
                    self.server = None
                    return
                time.sleep(0.2)
            for pid in self.left():
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.server = None

    def kill(self):
        """Ends the running child and what it started."""
        self.kill_child()
        if self.server:
            self.server_gone()

    def kill_child(self):
        if self.child is None:
            return
        for what, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 20)):
            try:
                os.killpg(self.child.pid, what)
            except ProcessLookupError:
                break
            try:
                self.child.wait(wait)
            except subprocess.TimeoutExpired:
                continue
        self.child = None

    # -- facts ----------------------------------------------------------------------------------------------------

    def facts(self):
        card = query(["name", "compute_cap", "memory.total", "driver_version", "vbios_version", "pcie.link.gen.max", "pcie.link.gen.current",
                      "pcie.link.width.max", "pcie.link.width.current", "clocks.max.sm", "clocks.max.mem", "power.limit", "display_active",
                      "memory.used"], self.card["index"])[0]
        cpu = re.search(r"model name\s*:\s*(.*)", pathlib.Path("/proc/cpuinfo").read_text())
        flags = re.search(r"flags\s*:\s*(.*)", pathlib.Path("/proc/cpuinfo").read_text())
        ram = {name: int(kib) // 1024 for name, kib in re.findall(r"(MemTotal|MemAvailable|SwapTotal):\s*(\d+)", pathlib.Path("/proc/meminfo").read_text())}
        try:
            system = platform.freedesktop_os_release().get("PRETTY_NAME", "")
        except OSError:
            system = ""

        def first(name, *more, places=()):
            path = tool(name, *places)
            lines = (output_of(path, *more) or "").splitlines() if path else []
            return next((line for line in lines if re.search(r"\d+\.\d+", line)), "not found")

        facts = {
            "card": card, "cards_in_the_machine": len(query(["index"])),
            "cpu": cpu.group(1) if cpu else platform.machine(), "threads": os.cpu_count(),
            "cpu_vectors": sorted(set((flags.group(1) if flags else "").split()) & {"avx2", "avx_vnni", "avx512f", "avx512_vnni"}),
            "ram_mib": ram, "system": system, "kernel": platform.release(), "python": platform.python_version(),
            "commit": self.commit, "changed_files": [line[3:] for line in self.changed.splitlines()], "built_for": self.archs, "turing_paths_test_build": bool(self.args.test_build),
            "tools": {"nvcc": first("nvcc", "--version", places=cuda_places()), "cargo": first("cargo", "--version"),
                      "c++": first("c++", "--version"), "glslc": first(os.environ.get("GLSLC", "glslc"), "--version"),
                      "nsys": first("nsys", "--version"), "ncu": first("ncu", "--version", places=cuda_places())},
        }
        (self.folder("facts") / "machine.json").write_text(json.dumps(facts, indent=1))
        say(f"  {card['name']}, {card['memory.total']} MiB, driver {card['driver_version']}, PCIe {card['pcie.link.gen.max']}.0 x{card['pcie.link.width.current']} "
            f"(at most x{card['pcie.link.width.max']}); {facts['cpu']}, {ram.get('MemTotal', 0) / 1024:.0f} GiB of RAM; commit {self.commit[:12]}")
        for name in ("nvcc", "cargo", "c++", "glslc"):
            if facts["tools"][name] == "not found":
                say(f"  {name} is not found: the build needs it (docs/user/quickstart.md)")

    # -- build ----------------------------------------------------------------------------------------------------

    def suites(self):
        there = {path.stem for path in (REPO / "crates/cuda/tests").glob("*.rs")} - set(NOT_TURING)
        cuda = [s for s in CUDA_SUITES if s in there] + sorted(there - set(CUDA_SUITES))
        models = [s for s in MODEL_SUITES if (REPO / f"crates/model/tests/{s}.rs").is_file()]
        real = [s for s, names in REAL_SUITES.items() if any(os.environ.get(name) for name in names)]
        if self.args.short:
            cuda, real = [s for s in cuda if s in SHORT_SUITES], []
            models = models[:1]
        return [("ares-cuda", s) for s in cuda] + [("ares-model", s) for s in models + real]

    def examples(self):
        return {path.stem for path in (REPO / "crates/cuda/examples").glob("*.rs")}

    def cargo_command(self, more):
        return ["cargo", *more, "--message-format=json-render-diagnostics"]

    def cargo(self, name, *more):
        """A cargo build; returns the programs it made and the build folder of ares-cuda."""
        command = self.cargo_command(more)
        listed = self.folder("build") / f"{name}.messages"
        with open(listed, "w") as out:
            record = self.step("build", name, command, limit=4 * 3600, stdout=out) if not self.done("build", name, command) else None
        if record is None:  # Built before: cargo names the programs again in a second.
            with open(listed, "w") as out:
                subprocess.run(command, cwd=REPO, env=self.env, stdout=out, stderr=subprocess.DEVNULL, check=False)
        elif record["code"]:
            tail = (self.out / "build" / f"{name}.txt").read_text(errors="replace").splitlines()[-25:]
            (self.out / "build" / f"{name}.json").unlink()
            raise Stop("the build failed; its last lines:\n" + "\n".join(tail))
        programs, folder = {}, None
        for line in listed.read_text().splitlines():
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("reason") == "compiler-artifact" and message.get("executable"):
                programs[f"{message['target']['kind'][0]}:{message['target']['name']}"] = message["executable"]
            if message.get("reason") == "build-script-executed" and "ares-cuda" in message.get("package_id", "") + message.get("out_dir", ""):
                folder = message["out_dir"]
        listed.unlink()
        return programs, folder

    def build(self):
        nvcc = os.environ.get("NVCC") or tool("nvcc", *cuda_places())
        if not nvcc:
            raise Stop("nvcc is not found: install the CUDA toolkit 13, or set NVCC or CUDA_PATH (docs/user/quickstart.md)")
        self.room_for_the_build()
        programs, folder = self.cargo("server", *SERVER_BUILD)
        more, _ = self.cargo("benches", "build", "--release", "-p", "ares-cuda", "--examples")
        programs |= more
        for package in ("ares-cuda", "ares-model"):
            tests = [f for p, s in self.all_suites() if p == package for f in ("--test", s)]
            # In release: the reference on the CPU takes most of a suite's time, and the build has the kernels already.
            more, _ = self.cargo(f"tests-{package}", "test", "--release", "--no-run", "-p", package, *tests)
            programs |= more
        peak = self.out / "build/peak"
        record = self.step("build", "peak", [nvcc, "-O3", "-std=c++17", "-arch=sm_75", "-o", peak, HERE / "peak.cu"])
        if record["code"] == 0:
            peak.chmod(0o755)
            programs["peak"] = str(peak)
        (self.out / "build/programs.json").write_text(json.dumps({"state": self.state, "programs": programs}))
        self.machine_code(folder)

    def room_for_the_build(self):
        """Stops before a build that would fill the drive."""
        place = next(folder for folder in (self.target, *self.target.parents) if folder.exists())
        free, needed = shutil.disk_usage(place).free / 2**30, 4 if self.done("build", "server", self.cargo_command(SERVER_BUILD)) else 12
        if free < needed:
            raise Stop(f"{free:.0f} GiB are free where cargo's target folder is and the build needs about {needed}: make room, or set CARGO_TARGET_DIR to a folder on another drive")

    def all_suites(self):
        """What is built: also the suites --short leaves out, so that a whole run after it builds nothing."""
        short, self.args.short = self.args.short, False
        try:
            return self.suites()
        finally:
            self.args.short = short

    def machine_code(self, folder):
        """Which classes each of the crate's modules has machine code for."""
        reader, lines = tool("cuobjdump", *cuda_places()), []
        modules = sorted(pathlib.Path(folder).glob("*.fatbin")) if folder else []
        if not reader or not modules:
            say("  the modules' machine code is not listed: " + ("cuobjdump is not found" if modules else "no module found"))
            return
        for module in modules:
            classes = sorted(set(re.findall(r"sm_(\d+)", output_of(reader, "-lelf", str(module)) or "")))
            lines.append(f"{module.name}: {', '.join(classes) or 'none'}")
        (self.out / "build/modules.txt").write_text("\n".join(lines) + "\n")
        missing = [line for line in lines if not set(self.archs.split(",")) <= set(re.findall(r"\d+", line.split(":")[1]))]
        say(f"  {len(modules)} modules with machine code for class {self.archs}" if not missing else "  WITHOUT machine code: " + "; ".join(missing))

    def programs(self):
        try:
            built = json.loads((self.out / "build/programs.json").read_text())
        except (OSError, ValueError):
            raise Stop("nothing is built yet: run the stage build first")
        if built["state"] != self.state:
            raise Stop("the checkout has changed since the build: run the stage build again")
        return built["programs"]

    # -- correct --------------------------------------------------------------------------------------------------

    def correct(self):
        programs = self.programs()
        for package, suite in self.suites():
            program = programs.get(f"test:{suite}")
            if not program:
                say(f"  {suite}: not built")
                continue
            self.suite(package, suite, program)
        if not self.args.short:
            for suite, why in OTHER_SUITES.items():
                say(f"  {suite} is not run: {why}")
        nowhere = self.folder("correct") / "no-models"
        nowhere.mkdir(exist_ok=True)
        self.step("correct", "self-check", [programs["bin:ares"], "--self-check", "quick", "--devices", "CUDA0", "--models-dir", nowhere, "--self-check-models", nowhere,
                                            "--self-check-out", self.out / "correct/self-check-report.json"])
        table.correctness(self.out, sys.stdout)

    def suite(self, package, suite, program):
        env = {"ARES_TEST_CUDA": "1", "RUST_BACKTRACE": "1"}
        command = [program, "--test-threads=1"]
        before = self.done("correct", suite, command)
        record = self.step("correct", suite, command, cwd=REPO / "crates" / package.removeprefix("ares-"), env=env)
        if before:
            return
        text = (self.out / "correct" / f"{suite}.txt").read_text(errors="replace")
        record |= table.test_counts(text)
        # A kernel that faults takes the card's context with it, and every test after it fails too: each one alone tells.
        alone = {}
        for name in record["failed"][:12]:
            say(f"    {name} FAILED; once more, alone")
            path = self.out / "correct" / f"{suite}.{re.sub(r'[^a-z0-9_]+', '-', name.lower())}.alone.txt"
            with open(path, "w") as log:
                try:
                    self.child = subprocess.Popen([program, "--exact", name, "--test-threads=1", "--nocapture"], cwd=REPO / "crates" / package.removeprefix("ares-"),
                                                  env={**self.env, **env}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    alone[name] = "passes alone" if self.child.wait(STEP_LIMIT) == 0 else "fails alone too"
                except subprocess.TimeoutExpired:
                    alone[name] = "does not end"
                finally:
                    self.kill()
        record["alone"] = alone
        (self.out / "correct" / f"{suite}.json").write_text(json.dumps(record, indent=1))

    # -- benches --------------------------------------------------------------------------------------------------

    def quiet(self):
        """What else is on the card, which would make every number wrong."""
        seen = []
        for _ in range(3):  # The card still counts as busy for a moment after a bench.
            time.sleep(1)
            now = query(["memory.used", "utilization.gpu"], self.card["index"])[0]
            seen.append([float(value) if re.fullmatch(r"[\d.]+", value) else 0 for value in now.values()])
        used, busy = (round(min(values)) for values in zip(*seen))
        if used > 1500 or busy > 15:
            say(f"  ATTENTION: {used} MiB of the card are in use and it is {busy} % busy. Close what uses it: the times will be too long.")

    def options(self, example):
        """The options the checkout's example reads."""
        return set(re.findall(r'"(--[a-z][a-z0-9-]*)"', (REPO / f"crates/cuda/examples/{example}.rs").read_text()))

    def arguments(self, example, wanted):
        """`wanted` without the options the checkout's example does not have."""
        known, kept, left_out, words = self.options(example), [], [], wanted.split()
        while words:
            word = words.pop(0)
            if word.startswith("--") and word not in known:
                left_out.append(word)
                if words and not words[0].startswith("--"):
                    words.pop(0)
                continue
            kept.append(word)
        if "--device" in known:
            kept = ["--device", "0", *kept]
        return kept, left_out

    def benches(self):
        programs, there = self.programs(), self.examples()
        self.quiet()
        if "peak" in programs:
            self.step("benches", "peak", [programs["peak"]])
        for name, example, whole, short in BENCHES:
            wanted = short if self.args.short else whole
            if wanted is None:
                continue
            if example not in there:
                say(f"  {name}: this checkout has no {example}")
                continue
            if name in NEEDS_OPTION and NEEDS_OPTION[name] not in self.options(example):
                say(f"  {name}: this checkout's {example} has no {NEEDS_OPTION[name]}")
                continue
            arguments, left_out = self.arguments(example, wanted)
            note = f"options this checkout's {example} does not have: {' '.join(left_out)}" if left_out else ""
            self.step("benches", name, [programs[f"example:{example}"], *arguments], sample=True, note=note)
        known = {example for _, example, _, _ in BENCHES}
        for example in sorted(there - known):
            say(f"  {example} is not run: {OTHER_BENCHES.get(example) or NOT_TURING.get(example) or 'this kit does not know it'}")

    # -- a model --------------------------------------------------------------------------------------------------

    def which_models(self):
        card = query(["memory.total"], self.card["index"])[0]["memory.total"]
        say(f"  no --model: this stage is skipped. Files for a card of {int(card) / 1024:.0f} GiB (fetch one yourself, the kit downloads nothing):")
        for name, size, where, repository in MODELS:
            say(f"    {name}, {size} GiB, {where}: huggingface.co/{repository}")

    def model(self):
        if not self.args.model:
            self.which_models()
            return
        file = model_file(self.args.model)
        kind, experts = gguf_kind(file)
        room = int(query(["memory.total"], self.card["index"])[0]["memory.total"])
        size = file.stat().st_size / 2**20
        say(f"  {file.name}: {kind}, {'a mixture of experts' if experts else 'dense'}, {size / 1024:.1f} GiB in this file")
        if not experts and size + 1500 > room:
            say(f"  a dense model has to fit the card's {room} MiB with its context: this one does not. Skipped.")
            return
        programs = self.programs()
        self.quiet()
        ares = programs["bin:ares"]
        work = Work(self.args.short)
        self.served("profile", lambda: self.step_profile(ares, file, work), file)
        nsys = tool("nsys")
        if nsys:
            self.served("nsys", lambda: self.nsys(nsys, ares, file, work), file)
        else:
            say("  nsys is not found: the kernels' shares of a step are left out (it is in the CUDA toolkit)")
        ncu = tool("ncu", *cuda_places())
        if not ncu:
            say("  ncu is not found: the counters of the heaviest kernels are left out (it is in the CUDA toolkit)")
        elif nsys and not self.args.short:
            self.served("ncu", lambda: self.ncu(ncu, ares, file, work), file)
        if self.args.short:
            return
        there = self.examples()
        if not experts and "weight_pass" in there:
            self.step("model", "weight-pass", [programs["example:weight_pass"], file, "--rows", "1,4,8"], sample=True)
        if experts and "expert_layer_bench" in there and "next" in file.name.lower():
            self.step("model", "expert-layer", [programs["example:expert_layer_bench"], file, "0"], sample=True)

    def served(self, name, run, file):
        """One part of the stage with a server; a fault ends the part, not the run."""
        command = [name, file, self.args.ram or "", *(["--short"] if self.args.short else [])]
        found = self.done("model", name, command)
        if found:
            say(f"  {name}: done before ({found['said']})")
            return
        begun = time.monotonic()
        try:
            facts = run()
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            self.failed += 1
            facts = {"said": f"{type(error).__name__}: {error}"}
        finally:
            self.kill()
        facts.setdefault("said", "ok")
        self.write("model", name, command, model=file.name, seconds=round(time.monotonic() - begun, 1), **facts)
        say(f"  {name}: {facts['said']}, {minutes(time.monotonic() - begun)}")

    def ares_command(self, ares, file, log, more=(), drafters="none"):
        return [ares, "--model", file, "--devices", "CUDA0", "--host", "127.0.0.1", "--port", self.args.port, "--context", 16384, "--parallel", 1,
                "--drafters", drafters, "--log-file", log, *(["--ram", self.args.ram] if self.args.ram else []), *more]

    def start(self, command, log, env=None, cwd=REPO):
        if port_taken(self.args.port):
            raise Stop(f"port {self.args.port} is in use: name another with --port")
        words = list(map(str, command))
        if "--log-file" in words:
            self.server = (os.path.realpath(self.programs()["bin:ares"]), words[words.index("--log-file") + 1])
        cache = self.out / "cache"  # Nothing is read from or written to the user's own.
        cache.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as out:
            self.child = subprocess.Popen(words, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                          env={**self.env, "XDG_CACHE_HOME": str(cache), **(env or {})})

    def ready(self, seconds=1800):
        begun, address = time.monotonic(), f"http://127.0.0.1:{self.args.port}/v1/models"
        while time.monotonic() - begun < seconds:
            if self.child.poll() is not None:
                raise RuntimeError(f"the server ended with {self.child.returncode} while it loaded: see its log")
            try:
                with urllib.request.urlopen(address, timeout=5) as answer:
                    models = [entry["id"] for entry in json.load(answer).get("data") or []]
                if models:
                    return models[0]
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError(f"the server was not ready after {minutes(seconds)}")

    def end_server(self):
        """Ctrl-C to the server alone, so that a profiler around it can write its report."""
        self.child.send_signal(signal.SIGINT)
        try:
            self.child.wait(300)
        except subprocess.TimeoutExpired:
            pass
        self.kill()

    def step_profile(self, ares, file, work):
        folder = self.folder("model")
        self.start(self.ares_command(ares, file, folder / "profile.log", ["--step-profile", 4]), folder / "profile.out")
        server = work.client(self.args.port, self.ready())
        work.warm(server)
        facts = {"prompt": work.prompt(server), "decode": work.decode(server)}
        say(f"    a prompt of {facts['prompt']['prompt_tokens']} tokens at {facts['prompt']['prompt_rate']:.0f}/s, {facts['decode']['written']} tokens written at "
            f"{facts['decode']['decode_rate']:.1f}/s")
        self.end_server()
        return facts

    def nsys(self, nsys, ares, file, work):
        folder = self.folder("model")
        session = f"ares-turing-{os.getpid()}"
        command = [nsys, "launch", f"--session-new={session}", "--trace=cuda", "--cuda-graph-trace=node", "--wait=primary", *self.ares_command(ares, file, folder / "nsys.log")]
        self.start(command, folder / "nsys.out")
        facts = {}
        try:
            server = work.client(self.args.port, self.ready())
            work.warm(server)
            for part, request in (("prompt", work.prompt), ("decode", work.decode)):
                report = folder / f"nsys-{part}.nsys-rep"
                subprocess.run([nsys, "start", f"--session={session}", f"--output={report}", "--force-overwrite=true", "--sample=none", "--cpuctxsw=none"], check=True, timeout=300,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                facts[part] = request(server)
                subprocess.run([nsys, "stop", f"--session={session}"], check=True, timeout=600, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                text = output_of(nsys, "stats", "--quiet", "--force-export=true", "--report", "cuda_gpu_kern_sum", "--format", "csv", str(report), seconds=600)
                if not text:
                    raise RuntimeError(f"nsys stats says nothing about the {part}")
                (folder / f"kernels-{part}.csv").write_text(text + "\n")
                report.with_suffix(".sqlite").unlink(missing_ok=True)  # What stats made of the report.
        finally:
            subprocess.run([nsys, "shutdown", f"--session={session}", "--kill=sigterm"], timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return facts

    def ncu(self, ncu, ares, file, work):
        folder = self.folder("model")
        heavy = []
        for part in ("prompt", "decode"):
            heavy += [row["Name"] for row in table.kernels(folder / f"kernels-{part}.csv")[:6]]
        heavy = sorted(set(re.sub(r"\(.*", "", name) for name in heavy))
        if not heavy:
            return {"said": "skipped: the heaviest kernels are not known, nsys gave none"}
        report = folder / "ncu.ncu-rep"
        command = [ncu, "--kernel-name", f"regex:^({'|'.join(map(re.escape, heavy))})$", "--filter-mode", "per-launch-config", "--launch-count", 1, "--graph-profiling", "node",
                   *(word for section in ("SpeedOfLight", "Occupancy", "LaunchStats", "MemoryWorkloadAnalysis", "WarpStateStats") for word in ("--section", section)),
                   "--force-overwrite", "--export", report, *self.ares_command(ares, file, folder / "ncu.log")]
        self.start(command, folder / "ncu.out")
        server = work.client(self.args.port, self.ready(3600))
        work.prompt(server)
        work.decode(server, 24)
        for pid in children(self.child.pid):  # ncu waits for the server and then writes its report.
            if pathlib.Path(f"/proc/{pid}/comm").read_text().strip() == "ares":
                os.kill(pid, signal.SIGINT)
        try:
            self.child.wait(600)
        except subprocess.TimeoutExpired:
            pass
        text = output_of(ncu, "--import", str(report), "--csv", "--page", "details", "--print-details", "all", seconds=600)
        if not text:
            said = (folder / "ncu.out").read_text(errors="replace")
            denied = "PERM" in said or "permission" in said.lower()
            return {"said": "skipped: the driver lets only root read the counters (docs/dev/turing-profiling.md says what opens them)" if denied else "ncu gave no report: see ncu.out"}
        (folder / "counters.csv").write_text(text + "\n")
        return {"kernels": heavy}

    # -- Strata ---------------------------------------------------------------------------------------------------

    def strata(self):
        """The same prompts to Ares and to Strata, A B B A, timed at the client."""
        if not self.args.strata:
            say("  no --strata: skipped")
            return
        file, ares, work = model_file(self.args.model), self.programs()["bin:ares"], Work(self.args.short)
        config, python, terminal = find_strata(self.args.strata.resolve(), file)
        folder = self.folder("strata")
        given = json.loads(config.read_text())
        settings = hashlib.sha256(config.read_bytes()).hexdigest()[:16]  # Never the text: the config can hold an API key.
        given["log"] = str(folder / "strata-engine.log")
        given["gpu"] = [int(self.card["index"])] if self.args.card is None else [self.args.card]
        for name in ("api_key", "port", "gpus_asked", "layer_split", "gpu_order", "gpu_roles", "vision"):
            given.pop(name, None)
        if "--vision" in given["args"]:
            given["args"].remove("--vision")
        drafts = self.args.drafters != "none"
        if not drafts:
            without_drafts(given)
        ours = folder / "strata.config"
        ours.write_text(json.dumps(given, indent=1))
        say(f"  Strata's settings: {config.name}, {'with' if drafts else 'without'} drafts on both sides")
        state = {f"XDG_{kind}_HOME": str(self.out / "strata-state") for kind in ("STATE", "DATA", "CONFIG", "CACHE")}
        # Strata picks the card by itself from `gpu`, so it has to see every one.
        env = {"PYTHONDONTWRITEBYTECODE": "1", "DO_NOT_TRACK": "1", "CUDA_VISIBLE_DEVICES": ",".join(c["index"] for c in query(["index"])), **state}
        if not drafts:
            env["STRATA_LOOKUP_MAX_T"] = "0"
        (self.out / "strata-state").mkdir(exist_ok=True)
        for number, engine in enumerate(("ares", "strata", "strata", "ares"), 1):
            name, command = f"{number}-{engine}", [engine, file, self.args.ram or "", self.args.drafters, settings, *(["--short"] if self.args.short else [])]
            found = self.done("strata", name, command)
            if found:
                say(f"  {name}: done before ({found['said']})")
                continue
            begun = time.monotonic()
            try:
                if engine == "ares":
                    self.start(self.ares_command(ares, file, folder / f"{name}.log", drafters=self.args.drafters), folder / f"{name}.out")
                else:
                    self.start([python, "serve/server.py", "--engine", "strata", "--config", ours, "--host", "127.0.0.1", "--port", self.args.port, "--offline", "--no-api-key"],
                               folder / f"{name}.out", env, terminal)
                server = work.client(self.args.port, self.ready())
                work.warm(server)
                facts = {"said": "ok", "drafts_asked": drafts, "prompt": work.prompt(server), "decode": work.decode(server)}
                say(f"  {name}: prompt {facts['prompt']['prompt_rate']:.0f}/s, decode {facts['decode']['decode_rate']:.1f}/s{table.drafted(facts)}")
            except (RuntimeError, OSError) as error:
                self.failed += 1
                facts = {"said": f"{type(error).__name__}: {error}"}
                say(f"  {name}: {facts['said']}")
            finally:
                if self.child:
                    self.child.terminate()
                self.kill()
            self.write("strata", name, command, model=file.name, engine=engine, seconds=round(time.monotonic() - begun, 1), **facts)
            time.sleep(3)

    # -- pack -----------------------------------------------------------------------------------------------------

    def pack(self):
        text = table.whole(self.out)
        (self.out / "table.md").write_text(text)
        (self.out / "kernels.md").write_text("\n".join(["# Every case of every bench", "", *table.bench_table(self.out, list)]) + "\n")
        clean = Cleaner({self.out: "out", self.target: "target"}, self.args.model, self.args.strata)
        target = self.out / f"ares-turing-{self.commit[:8]}{'-short' if self.args.short else ''}.zip"
        left_out = []
        for older in self.out.glob("ares-turing-*.zip"):  # One file to send, not several.
            older.unlink()
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.out.rglob("*")):
                name = path.relative_to(self.out)
                if not path.is_file() or name.parts[0] in ("cache", "strata-state") or path.suffix not in (".md", ".txt", ".json", ".csv", ".log", ".out") or name.name == "programs.json":
                    continue
                cleaned = clean(path.read_text(errors="replace"))
                if clean.finds(cleaned) or clean.finds(str(name)):
                    left_out.append(str(name))
                    continue
                archive.writestr(zipfile.ZipInfo(f"ares-turing/{name}", time.localtime()[:6]), cleaned, zipfile.ZIP_DEFLATED)
        for name in left_out:
            say(f"  {name} is NOT in the archive: a name of this machine is still in it")
        say(f"  the table: {self.out / 'table.md'}")
        say(f"  to send:   {target} ({target.stat().st_size // 1024} KiB; look into it first)")


# ---- the work a server gets ----------------------------------------------------------------------------------------


class Work:
    """One long prompt and one long reply, made from texts of this repository, sent as tools/agent-load.py sends its own."""

    def __init__(self, short):
        spec = importlib.util.spec_from_file_location("agent_load", REPO / "tools/agent-load.py")
        self.load = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.load)
        self.chars, self.tokens = (9000, 128) if short else (36000, 512)
        self.sent = 0

    def client(self, port, model):
        return self.load.Server(f"http://127.0.0.1:{port}", 1800, model)

    def ask(self, server, text, tokens):
        # The first line differs each time: nothing comes from the prompt cache.
        self.sent += 1
        record = server.stream([{"role": "user", "content": f"Run {self.sent}-{time.time_ns()}.\n\n{text}"}], tokens, {}, time.monotonic())
        if "error" in record:
            raise RuntimeError(f"a request failed: {record['error']}")
        parts = record["text"]
        first, span = parts[0][0] - record["sent"], parts[-1][0] - parts[0][0]
        each = record["written"] / sum(chars for _, chars in parts)
        read = record["prompt"] - (record["cached"] or 0)
        return {"prompt_tokens": record["prompt"], "written": record["written"], "first_token_s": round(first, 3), "prompt_rate": round(read / first, 1),
                "decode_rate": round(sum(chars for _, chars in parts[1:]) * each / span, 2) if span > 0 else 0.0, "timings": record["timings"]}

    def warm(self, server):
        self.ask(server, "Say hello.", 16)

    def prompt(self, server):
        pieces = self.load.pieces(sorted(REPO.glob("crates/*/src/**/*.rs")), 7000)
        text = "\n\n".join(piece for piece, _ in zip(pieces, range(self.chars // 7000 + 2)))[: self.chars]
        return self.ask(server, text + "\n\nWhat is the text above about?", 4)

    def decode(self, server, tokens=None):
        return self.ask(server, "Explain in detail, in plain English prose, how a computer runs a program.", tokens or self.tokens)


# ---- helpers -------------------------------------------------------------------------------------------------------


def port_taken(port):
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def children(pid):
    """Every process below `pid`."""
    parents = {}
    for entry in pathlib.Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                parents.setdefault(int((entry / "stat").read_text().rpartition(")")[2].split()[1]), []).append(int(entry.name))
            except (OSError, IndexError):
                continue
    found = [pid]
    for one in found:
        found.extend(parents.get(one, []))
    return found[1:]


def gguf_kind(path):
    """The architecture a GGUF file names, and whether it is a mixture of experts."""
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as file:
        def number(form):
            return struct.unpack("<" + form, file.read(struct.calcsize(form)))[0]

        def text():
            return file.read(number("Q")).decode(errors="replace")

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                of, count = number("I"), number("Q")
                if of in sizes:
                    file.seek(count * struct.calcsize(sizes[of]), 1)
                else:
                    for _ in range(count):
                        value(of)
                return None
            return number(sizes[kind])

        if file.read(4) != b"GGUF":
            raise Stop(f"{path.name} is not a GGUF file")
        number("I")
        number("Q")
        found = {}
        for _ in range(number("Q")):
            name = text()
            found[name] = value(number("I"))
    kind = found.get("general.architecture", "unknown")
    return kind, bool(found.get(f"{kind}.expert_count"))


def model_file(path):
    """`path` with its folder. A link stays one: Hugging Face's cache links the name to a file named by its hash, and the
    engines read the name (the parts of a split file, a run config)."""
    file = path.absolute()
    if not file.is_file():
        raise Stop(f"--model {file}: there is no such file")
    return file


DRAFT_OPTIONS = ("--mtp", "--spec", "--spec-min-p", "--spec-long-ctx", "--batch-mtp", "--draft")


def without_drafts(given):
    """Turns every draft off in a run config of Strata. `"drafting": "off"` alone keeps the drafts from the text so far, and
    for Qwen4 the MTP block too. Without --spec no window is wider than one row."""
    given |= {"drafting": "off", "mtp": False, "qwen4_mtp_mode": "off"}
    for key in ("args", "user_args"):
        words, kept, dropped = given.get(key) or [], [], False
        for word in map(str, words):
            if word.startswith("--"):
                dropped = word in DRAFT_OPTIONS
            if not dropped:
                kept.append(word)
        if words:
            given[key] = kept


def find_strata(place, model):
    """The run config of Strata's setup for `model`, its Python and the folder its server starts in."""
    if place.is_file():
        configs, roots = [place], [place.parent, place.parent.parent]
    else:
        configs, roots = [*place.glob("strata-*.json"), *place.glob("terminal/strata-*.json")], [place]
    fitting = []
    for path in configs:
        try:
            given = json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(given, dict) and "exe" in given and any(model.name in str(word) for word in given.get("args", [])):
            fitting.append(path)
    if not fitting:
        raise Stop(f"--strata {place}: no run config (strata-*.json) there names {model.name}. Set the model up in Strata first, or give the config itself")
    if len(fitting) > 1:
        raise Stop("--strata: several run configs name this model, give one of them: " + ", ".join(path.name for path in fitting))
    exe = json.loads(fitting[0].read_text()).get("cwd")
    for root in [*roots, *([pathlib.Path(exe)] if exe else [])]:
        for terminal in (root / "terminal", root):
            python = next((p for p in (terminal / ".venv/bin/python", root / ".venv/bin/python", terminal / "python/bin/python3") if p.is_file()), None)
            if (terminal / "serve/server.py").is_file() and python:
                return fitting[0], python, terminal
    raise Stop(f"--strata {place}: serve/server.py with its Python (.venv) is not found there")


class Cleaner:
    """Takes the names of the machine and of its user, folders and serial numbers out of a text."""

    # Names that say nothing about a person or a machine, and that the texts use as words.
    COMMON = {"root", "ares", "user", "admin", "ubuntu", "debian", "fedora", "arch", "nixos", "localhost", "linux", "home", "cuda", "test", "strata", "dev", "build", "server", "desktop", "pc"}
    ID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

    SYSTEM = r"(?!(?:usr|opt/cuda|proc|sys|lib|lib64|bin|etc|dev|v1|rustc)/)"
    PART = r"[^\s\"'`,;:()\[\]{}<>|/]+"
    # Also inside a JSON text in a JSON text, where each quote has backslashes before it.
    SECRETS = (r"(?i)(api[_-]?key(?:\\n|[\\\"'\s:=,])+)[^\s\"'\\,}\]]+", r"(?i)((?:token|api key)[\\\"']*\s*[:=]\s*[\\\"']*)(?=[^\s\"'\\,}\]]{8})[^\s\"'\\,}\]]+",
               r"(?i)(\bbearer\s+)[^\s\"'\\,}\]]+")

    def __init__(self, folders, *files):
        """`folders`: what stands for the folders of this run. The folder of each file becomes `models`."""
        home = pathlib.Path.home()
        host = os.uname().nodename
        self.names = {}
        for name, stands in ((host, "HOST"), (host.split(".")[0], "HOST"), (home.name, "USER"), (os.environ.get("USER", ""), "USER"), (os.environ.get("SUDO_USER", ""), "USER")):
            if name and name.lower() not in self.COMMON and len(name) > 1:
                self.names[name] = stands
        self.folders = {str(REPO): "checkout", **{str(folder): stands for folder, stands in folders.items()}}
        for file in files:
            if file:
                for path in (pathlib.Path(file).absolute(), pathlib.Path(file).resolve()):
                    self.folders[str(path.parent)] = "models"

    def __call__(self, text):
        for folder in sorted(self.folders, key=len, reverse=True):
            text = text.replace(folder, self.folders[folder])
        for secret in self.SECRETS:
            text = re.sub(secret, r"\1REMOVED", text)
        # Any other folder: only the last part of the path stays. The system's own folders are no secret. A folder's name may
        # hold spaces between quotes, and elsewhere where a capital follows ("/mnt/Anna Smith/").
        text = re.sub(r"\bfile://(?=/)", "", text)
        text = re.sub(rf"(?<=[\"'])(?:/|~/){self.SYSTEM}(?:(?! -)[^\"'\n])*/", ".../", text)
        text = re.sub(rf"(?:(?<![\w.~:/-])/|~/){self.SYSTEM}(?:{self.PART}(?: [A-Z]{self.PART[:-1]}*)*/)+", ".../", text)
        text = re.sub(self.ID, "ID", text, flags=re.I)
        text = re.sub(r"(?i)\b((?:serial|board)[ _-]?(?:number|id)?\"?\s*[:=]\s*\"?)[\w-]{6,}", r"\1REMOVED", text)
        text = re.sub(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", "MAC", text, flags=re.I)
        for name in sorted(self.names, key=len, reverse=True):
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", self.names[name], text, flags=re.I)
        return text

    def finds(self, text):
        """What of it is still in a text, inside a longer word. A short name is in many words by chance (kern in kernel)."""
        lower = text.lower()
        return [name for name in [*self.names, str(pathlib.Path.home())] if len(name) > 7 and name.lower() in lower]


# ---- the plan ------------------------------------------------------------------------------------------------------

# Minutes of each stage, whole and short. Measured with 16 threads and an RTX 4070; a 2080 Ti's benches take little longer,
# since most of them run for a fixed time or a fixed number of launches.
TAKES = {"facts": (0, 0), "build": (15, 15), "correct": (14, 5), "benches": (8, 2), "model": (5, 1), "strata": (20, 8), "pack": (0, 0)}
DOES = {
    "facts": "the card, the driver, the toolkit, the CPU, the RAM and the commit",
    "build": "the server, the benches and the tests for class 7.5 (only the first time)",
    "correct": "the kernels against the CPU reference, then the self-check on a made-up model",
    "benches": "what the card can do at most, then every bench of a kernel Turing runs",
    "model": "one long prompt and one long reply: speed, step profile, nsys and ncu where installed",
    "strata": "the same file and prompts on Strata and on Ares in turn",
    "pack": "the table and one zip to send",
}


def check(kit, stages, args):
    """What would stop a late stage, found before the first one."""
    if args.model:
        gguf_kind(model_file(args.model))
    if args.strata and "strata" in stages:
        if not args.model:
            raise Stop("--strata needs --model: the same file on both engines")
        find_strata(args.strata.resolve(), model_file(args.model))
    if args.model and {"model", "strata"} & set(stages) and port_taken(args.port):
        raise Stop(f"port {args.port} is in use: name another with --port")


def show_plan(kit, stages, args):
    print(f"\nAres on Turing: {kit.card['name']}, commit {kit.commit[:12]}{', --short' if args.short else ''}\n")
    total = 0
    for stage in stages:
        takes = TAKES[stage][args.short]
        skipped = {"model": not args.model, "strata": not args.strata}.get(stage)
        total += 0 if skipped else takes
        when = "skipped, no --" + stage if skipped else f"about {takes} min" if takes else "seconds"
        print(f"  {stage:<8} {when:<22} {DOES[stage]}")
    print(f"\n  together about {total} minutes on a fast machine. It can be stopped with Ctrl-C and goes on with the same command.")
    print(f"  It writes into {kit.out} and into cargo's target folder {kit.target}\n  (about 12 GB in all), nowhere else. It needs no root, downloads no model and sends nothing.")
    print("  Close what uses the card (browser, games, other engines) before the stages benches and model.\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", metavar="STAGE", help=", ".join(STAGES) + " (default: all, in this order)")
    parser.add_argument("--short", action="store_true", help="the most important suites and benches: about 10 minutes after the build")
    parser.add_argument("--model", type=pathlib.Path, metavar="FILE", help="a GGUF file for the stages model and strata (of a split file the first part)")
    parser.add_argument("--ram", metavar="SIZE", help="what Ares may hold in RAM for a mixture, such as 24G (default: Ares decides)")
    parser.add_argument("--strata", type=pathlib.Path, metavar="FOLDER", help="Strata's folder, or the run config of its setup for the model")
    parser.add_argument("--drafters", default="none", metavar="LIST", help="for the stage strata: draft on both sides, such as mtp (Ares fetches a drafter the file lacks)")
    parser.add_argument("--card", type=int, metavar="N", help="the card's number in nvidia-smi (default: the first Turing card)")
    parser.add_argument("--port", type=int, default=8765, help="a free port on 127.0.0.1 for the servers")
    parser.add_argument("--out", type=pathlib.Path, metavar="FOLDER", help="where the results go (default: turing-kit in cargo's target folder)")
    parser.add_argument("--again", action="append", default=[], metavar="NAME", help="run a finished test or bench again")
    parser.add_argument("--plan", action="store_true", help="only say what would be done")
    parser.add_argument("--test-build", metavar="CLASSES", help="for developers without a Turing card: build the Turing paths for these classes, such as 86,89, and run there")
    args = parser.parse_args()
    unknown = [stage for stage in args.stages if stage not in STAGES]
    if unknown:
        parser.error(f"no stage {unknown[0]}: {', '.join(STAGES)}")
    if not sys.platform.startswith("linux"):
        parser.error("this kit runs on Linux only")
    stages = [stage for stage in STAGES if not args.stages or stage in args.stages]
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # A closed terminal; nohup ignores it.
        signal.signal(signal.SIGHUP, signal.default_int_handler)
    kit = None
    try:
        kit = Kit(args)
        show_plan(kit, stages, args)
        check(kit, stages, args)
        if args.plan:
            return 0
        kit.out.mkdir(parents=True, exist_ok=True)
        stopped = None
        for stage in stages:
            if stopped and stage != "pack":  # What was done before is still worth sending.
                continue
            begun, why = time.monotonic(), ""
            say(f"{stage}: {DOES[stage]}")
            try:
                getattr(kit, stage)()
            except Exception as error:
                kit.kill()
                if not isinstance(error, Stop):
                    traceback.print_exc()
                stopped, why = f"{stage}: {error}", f", stopped: {error}"
                say(f"stopped: {error}")
            took = time.monotonic() - begun
            with open(kit.out / "times.txt", "a") as log:
                log.write(f"{stage}{' --short' if args.short else ''}: {took:.0f} s{why}\n")
            say(f"{stage}: {minutes(took)}\n")
        if kit.failed:
            say(f"{kit.failed} test or bench failed. That is a result too: it is in the archive with its output.")
        if stopped:
            say(f"The run stopped early, at {stopped}")
            return 1
        return 0
    except Stop as error:
        say(f"stopped: {error}")
        return 1
    except KeyboardInterrupt:
        say("stopped. The same command goes on from here.")
        return 130
    finally:
        if kit:
            kit.kill()


if __name__ == "__main__":
    sys.exit(main())
