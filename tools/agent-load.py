#!/usr/bin/env python3
"""Runs several agents at once against one OpenAI-compatible server and measures their throughput.

With several agents, prompts are read while other replies are written most of the time, so the
numbers that compare engines are the turns finished a minute and the tokens written a second over
the whole run. The work is the same for every engine (Ares, llama-server, Strata):

- `--agents` agents start `--stagger` seconds apart. They share one system prompt (the texts of
  their tools and this repository's AGENTS.md). Each has a task and files of its own: Rust
  sources, the output of searches, listings and configuration files, English documents, and
  documents and sources in turn.
- Each of the `--turns` turns sends the whole conversation. It has grown by the engine's own reply
  and by a tool output of `--tool-chars` characters (about 2K tokens). Before each next request
  `--tool-seconds` pass, as if the tool ran.
- The lengths of the replies follow a fixed plan around `--reply-tokens`. `max_tokens` and
  `ignore_eos` hold them, at temperature 0 with thinking off. Ares and llama-server do this on the
  chat route. Strata's chat route does not read `ignore_eos`: ban its end tokens there with
  `--body '{"logit_bias": {"<id>": -100}}'`. That can cost Strata speed: with a bias it draws every
  row through its sampler, leaves out its tree drafts, and its drafter does not see the bias.
  Measure Strata with and without it before you publish a comparison. A reply of another length is
  named in the output.
- The texts come from this checkout: compare runs only where the printed work id is the same.

The first line of the system prompt holds a run tag, by default a new one each time, so a run finds
nothing of an earlier one in the prompt cache. `--tag` with an earlier run's tag sends its requests
again.

For a server that asks for a key, set AGENT_LOAD_API_KEY, or give `--api-key` (which other users of
the machine can see in the process list). `--json` does not write it.

Give the server at least as many slots as there are agents. A prompt counts as waiting from its
request to its first token, and that includes a wait in the server's queue. A server that queues
requests writes the other replies at full speed meanwhile, which makes "one reply, another prompt
waits" look good; its turns a minute show the truth.

With `--pid` (the server's) it also samples the RAM of the server's process tree:

- "Peak RAM of the server" is what the kernel cannot drop: anonymous pages, swap, shared memory with
  page-locked buffers, and the pages of mapped files that the server has locked (Strata locks its
  per-layer table when it fits). CUDA's page-locked buffers count at their whole size: when RAM is
  short the kernel takes their pages out of the process's page table, so its RSS no longer shows
  them, but they stay in RAM.
- "Peak RAM with mapped files" adds the other resident pages of mapped files, once for each process
  that maps them. Compare this sum for a mixture of experts: llama-server, and Strata with
  `--mmap-experts`, keep experts in mapped files, where Ares has them in buffers of its own. Files
  that a server reads without mapping them are in neither sum.
- How far the machine's available RAM fell is a check on the first sum; other programs move it too.
  Without `--available-before` it leaves out all that the server took while it loaded.

It exits with 1 if a request failed. A reply that ends for another reason than stop, length or
tool_calls has failed, and so has one that ends as "length" before the length it was asked for. An
agent whose request failed stops there. Stopped by Ctrl-C or SIGTERM, it still reports the replies
it has, and exits with 1.

    tools/agent-load.py --url http://127.0.0.1:19850 --warm --pid 1234 --json run.json
"""

import argparse
import hashlib
import http.client
import itertools
import json
import os
import pathlib
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse

REPO = pathlib.Path(__file__).resolve().parent.parent

RULES = """You are a coding agent in a terminal. You work on one task over many turns, together with
a harness that runs your tools.

- The harness chooses and runs the tools and gives you each output as a message. Never write a tool
  call yourself and never ask for one: answer in plain text.
- After each tool output say what it shows, how it bears on the task, what is still open and what
  you want to see next. Go into detail: every answer has at least 400 words.
- Name files, functions and settings exactly as they are written.
- Do not repeat a file back, and do not invent content that you have not seen."""

# name, what it does, parameters (name, type, what it is)
TOOLS = [
    ("read", "Reads a file and returns its text with the path in the first line. A long file comes in pieces: the output says from which character it goes on.",
     [("path", "string", "Path of the file, relative to the root of the repository"), ("offset", "integer", "The first character to return, 0 by default"), ("limit", "integer", "The most characters to return")]),
    ("write", "Writes a file, and replaces it if it exists. The directory must exist. Read a file before you replace it.",
     [("path", "string", "Path of the file, relative to the root of the repository"), ("content", "string", "The whole text of the file")]),
    ("edit", "Replaces one passage of a file. The passage must occur exactly once unless `all` is set; otherwise nothing is changed and the call fails.",
     [("path", "string", "Path of the file"), ("old", "string", "The passage to replace, with its white space"), ("new", "string", "What takes its place"), ("all", "boolean", "Replace every occurrence")]),
    ("search", "Searches the files of a directory for a regular expression and returns path, line number and line of each match, sorted by path.",
     [("pattern", "string", "A regular expression"), ("path", "string", "Where to search, the root by default"), ("glob", "string", "Only files whose name matches, for example *.rs"), ("context", "integer", "Lines to show around each match")]),
    ("list", "Lists the entries of a directory with their size and kind. Hidden entries are left out unless they are asked for.",
     [("path", "string", "The directory"), ("depth", "integer", "How many levels to go down, 1 by default"), ("hidden", "boolean", "List hidden entries too")]),
    ("shell", "Runs a command in a shell at the root of the repository and returns its output and exit code. A command that runs longer than its limit is stopped.",
     [("command", "string", "The command line"), ("seconds", "integer", "The time limit, 120 by default"), ("background", "boolean", "Return at once and report when the command ends")]),
    ("fetch", "Fetches a page over HTTPS and returns its text without markup. Pages behind a login are not reachable.",
     [("url", "string", "The address of the page"), ("question", "string", "What to look for in the page")]),
    ("tasks", "Keeps the list of steps of the current work. Give the whole list each time; exactly one step is in progress.",
     [("steps", "array", "The steps in their order, each with a text and one of the states open, in progress and done")]),
    ("diagnostics", "Returns the errors and warnings that the compiler and the linter have for a file or for the whole workspace.",
     [("path", "string", "A file, or nothing for the whole workspace"), ("level", "string", "error, warning or all")]),
    ("history", "Shows the commits that touched a file, newest first, with author, date and subject, and the change of one commit if it is named.",
     [("path", "string", "The file"), ("count", "integer", "How many commits to show"), ("commit", "string", "Show the change of this commit")]),
]

# What each agent reads and is asked. Agents beyond the fourth start again with other files.
ROLES = [
    ("rust", "Task: find out how this code handles memory that runs out, and where an error could be lost on "
             "its way to the caller. You get the source files one after another.",
     "Go on with the task: explain in detail what this output shows."),
    ("tools", "Task: find out how this project is laid out and built, and what its checks run, from the output of "
              "searches, listings and configuration files. You get one output after another.",
     "Go on with the task: explain in detail what this output shows."),
    ("english", "Task: write a guide for a new developer from the documents you are given one after another. Say "
                "what each contributes, and where two of them disagree.",
     "Go on with the task: explain in detail what this output shows."),
    ("mixed", "Task: check whether the documents of this project still describe what the code does. You get "
              "documents and source files in turn.",
     "Go on with the task: explain in detail what this output shows."),
]
# Agents that take their files from one list step through it this far apart.
LANES = 16

# The lengths of the replies in units of --reply-tokens; their mean is 1. The default stays below
# 256 tokens, where Ares and Strata end a reply that repeats one token.
LENGTHS = (1.0, 0.5, 1.5, 0.75, 1.25, 0.5, 1.75, 0.75)


def pieces(files, chars):
    """Pieces of `chars` characters of the files, in order, each under its path."""
    for path in files:
        text = path.read_text(errors="replace")
        for start in range(0, len(text), chars):
            piece = text[start : start + chars]
            if len(piece) >= chars // 2:
                yield f"{path.relative_to(REPO)} (from character {start}):\n{piece}"


# What the agent of the tools searches for.
SEARCHES = ("unsafe", "TODO|not built", "#\\[test\\]", "tracing::(warn|error)", "pub trait", "Mutex", "impl Drop", "env::var")


def tool_pieces(lane, chars):
    """What the tools of an agent return but whole files, `chars` characters each: matches of a search,
    a listing of a directory, and a configuration file or a script, in turn."""
    sources = sorted(REPO.glob("crates/*/src/**/*.rs"))

    def matches():
        for turn in itertools.count(lane):
            pattern = SEARCHES[turn % len(SEARCHES)]
            wanted = re.compile(pattern)
            lines, size = [], 0
            for path in sources[(7 * turn) % len(sources) :] + sources[: (7 * turn) % len(sources)]:
                for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                    if wanted.search(line) and size < chars:
                        lines.append(f"{path.relative_to(REPO)}:{number}:{line.strip()[:160]}")
                        size += len(lines[-1]) + 1
                if size >= chars:
                    break
            yield f"search pattern={pattern!r} path=crates\n" + "\n".join(lines)[:chars]

    def listings():
        crates = sorted({path.parent for path in REPO.glob("crates/*/*/**/*") if path.is_file()})
        for turn in itertools.count(3 * lane):
            lines, size = [], 0
            for directory in crates[turn % len(crates) :] + crates[: turn % len(crates)]:
                for path in sorted(p for p in directory.iterdir() if p.is_file()):
                    if size < chars:
                        lines.append(f"-rw-r--r-- {path.stat().st_size:>9} {path.relative_to(REPO)}")
                        size += len(lines[-1]) + 1
                if size >= chars:
                    break
            yield "list depth=9\n" + "\n".join(lines)[:chars]

    configured = [*sorted(REPO.glob(".github/workflows/*.yml")), REPO / "Cargo.toml", REPO / "Cargo.lock",
                  *sorted(REPO.glob("crates/*/Cargo.toml")), *sorted(REPO.glob("tools/*.py"))]
    first = 5 * lane % len(configured)
    whole = itertools.cycle(list(pieces(configured[first:] + configured[:first], chars)))
    return itertools.chain.from_iterable(zip(matches(), listings(), whole))


def tool_outputs(agent, chars):
    """The tool outputs of one agent: the same for every run on this checkout."""
    lane = agent % LANES
    kind = ROLES[agent % len(ROLES)][0]
    rust = pieces(sorted(REPO.glob("crates/*/src/**/*.rs"))[lane::LANES], chars)
    documents = sorted(REPO.glob("docs/dev/**/*.md"))
    # A few documents apart, so that agents side by side read different ones.
    first = 5 * lane % len(documents)
    english = pieces(documents[first:] + documents[:first], chars)
    if kind == "rust":
        return rust
    if kind == "english":
        return english
    if kind == "tools":
        return tool_pieces(lane, chars)
    return itertools.chain.from_iterable(zip(english, rust))


def system_prompt(tag):
    tools = [
        {"name": name, "description": text, "parameters": {
            "type": "object",
            "properties": {p: {"type": kind, "description": what} for p, kind, what in parameters},
            "required": [parameters[0][0]]}}
        for name, text, parameters in TOOLS
    ]
    return (f"Run {tag}\n\n{RULES}\n\n# Tools the harness runs\n\n"
            + "\n".join(json.dumps(tool, indent=1) for tool in tools)
            + "\n\n# The rules of the project\n\n" + (REPO / "AGENTS.md").read_text())


def plan(args):
    """The fixed part of the run: for each agent the messages it adds and the lengths it asks for."""
    agents = []
    for agent in range(args.agents):
        _, task, reminder = ROLES[agent % len(ROLES)]
        outputs = list(itertools.islice(tool_outputs(agent, args.tool_chars), args.turns))
        if len(outputs) < args.turns:
            raise SystemExit(f"agent {agent + 1} has files for {len(outputs)} turns only")
        said = [f"Tool output:\n{output}\n\n{reminder}" for output in outputs]
        said[0] = f"{task} You are agent {agent + 1}.\n\n{said[0]}"
        lengths = [max(1, round(args.reply_tokens * LENGTHS[(3 * agent + turn) % len(LENGTHS)]))
                   for turn in range(args.turns)]
        agents.append({"said": said, "lengths": lengths})
    return agents


def work_id(args, agents):
    """Names the work but for the tag and `--body`, which an engine may need to do the same work."""
    fixed = [system_prompt(""), agents, args.stagger, args.tool_seconds]
    return hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()[:12]


class Server:
    def __init__(self, url, timeout, model=None, key=None):
        parts = urllib.parse.urlsplit(url)
        self.connect = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self.host, self.path, self.timeout = parts.netloc, parts.path.rstrip("/"), timeout
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.model = model or self.first_model()

    def first_model(self):
        connection = self.connect(self.host, timeout=self.timeout)
        connection.request("GET", f"{self.path}/v1/models", headers=self.headers)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        if response.status != 200:
            raise RuntimeError(f"/v1/models: HTTP {response.status}: {body[:300]!r}")
        return json.loads(body)["data"][0]["id"]

    def stream(self, messages, tokens, more, begun):
        """Sends one request and reads its stream. Never raises: a failure is the record's `error`.

        Times are seconds since `begun`; `text` has a pair (time, characters) for each part."""
        body = {
            "model": self.model, "messages": messages, "max_tokens": tokens, "temperature": 0,
            "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
            "stream": True, "stream_options": {"include_usage": True},
        }
        for name, value in more.items():
            body[name] = value
            if value is None:
                del body[name]
        data = json.dumps(body).encode()
        record = {"asked": tokens, "sent": time.monotonic() - begun, "text": [], "content": "", "thinking": ""}
        connection = self.connect(self.host, timeout=self.timeout)
        try:
            connection.request("POST", f"{self.path}/v1/chat/completions", body=data,
                               headers={"Content-Type": "application/json", **self.headers})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read()[:300].decode(errors='replace')}")
            self.read(response, record, begun)
        except Exception as error:  # noqa: BLE001 - told in the report, whatever it is
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            connection.close()
        record["ended"] = time.monotonic() - begun
        return record

    def read(self, response, record, begun):
        done = False
        usage = {}
        while not done:
            line = response.readline()
            now = time.monotonic() - begun
            if now - record["sent"] > self.timeout:
                raise TimeoutError(f"no whole reply after {self.timeout:.0f} s")
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                continue
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"the stream says: {json.dumps(event['error'])[:300]}")
            usage = event.get("usage") or usage
            record["timings"] = event.get("timings") or record.get("timings")
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
                calls = json.dumps(delta["tool_calls"]) if delta.get("tool_calls") else ""
                record["content"] += content + calls
                record["thinking"] += thinking
                if content or thinking or calls:
                    record["text"].append((round(now, 4), len(content + thinking + calls)))
                record["finish"] = choice.get("finish_reason") or record.get("finish")
        if not done and not record.get("finish"):
            raise RuntimeError("the stream ended before the reply did")
        finish = record.get("finish")
        if finish not in ("stop", "length", "tool_calls"):
            raise RuntimeError(f"the reply ended with finish_reason {json.dumps(finish)}")
        if not record["text"]:
            raise RuntimeError("the reply has no text")
        if "completion_tokens" not in usage or "prompt_tokens" not in usage:
            raise RuntimeError("the reply came without its usage, so its tokens cannot be counted")
        record["written"] = usage["completion_tokens"]
        record["prompt"] = usage["prompt_tokens"]
        details = usage.get("prompt_tokens_details") or {}
        record["cached"] = details.get("cached_tokens", (record.get("timings") or {}).get("cache_n"))
        # An engine can end a reply this way after a fault of its own, or when its context is full.
        if finish == "length" and record["written"] < record["asked"]:
            raise RuntimeError(f"the reply ended as \"length\" after {record['written']} of {record['asked']} tokens")


def run_agent(server, args, system, agent, work, begun, records):
    messages = [{"role": "system", "content": system}]
    time.sleep(max(0.0, begun + agent * args.stagger - time.monotonic()))
    for turn, (said, tokens) in enumerate(zip(work["said"], work["lengths"])):
        if turn:
            time.sleep(args.tool_seconds)
        messages.append({"role": "user", "content": said})
        record = server.stream(messages, tokens, args.body, begun)
        record.update(agent=agent + 1, turn=turn + 1)
        records.append(record)
        if "error" in record:
            print(f"agent {agent + 1} turn {turn + 1} FAILED: {record['error']}", file=sys.stderr, flush=True)
            return
        messages.append({"role": "assistant", "content": record["content"] or record["thinking"]})


def driver_buffers(maps):
    """The page-locked buffers of CUDA in a /proc/<pid>/maps, as inode -> bytes: shared mappings of
    /dev/zero in a process that has an NVIDIA device open. Empty for any other process."""
    buffers = {}
    if "/dev/nvidia" not in maps:
        return buffers
    for line in maps.splitlines():
        parts = line.split()
        if len(parts) > 5 and parts[5] == "/dev/zero" and parts[1].endswith("s"):
            start, end = parts[0].split("-")
            buffers[parts[4]] = buffers.get(parts[4], 0) + int(end, 16) - int(start, 16)
    return buffers


def tmpfs_devices(mountinfo):
    """The devices of file systems in RAM, as /proc/<pid>/maps writes them. Pages of their files are
    shared memory to the kernel."""
    devices = set()
    for line in mountinfo.splitlines():
        before, _, after = line.partition(" - ")
        if after.split()[0] in ("tmpfs", "devtmpfs"):
            major, minor = before.split()[2].split(":")
            devices.add(f"{int(major):02x}:{int(minor):02x}")
    return devices


def mappings(smaps, in_ram):
    """The mappings of a /proc/<pid>/smaps that have an inode: the inode, whether it is shared
    memory (or else a file), and the sizes in bytes by their names. `in_ram`: `tmpfs_devices`."""
    found, sizes = [], {}
    for line in smaps.splitlines():
        parts = line.split(maxsplit=5)
        if not parts[0].endswith(":"):
            sizes = {}
            if parts[4] != "0":
                path = parts[5] if len(parts) > 5 else ""
                shared = parts[3] in in_ram or path.startswith(("/dev/zero", "/SYSV", "/memfd:"))
                found.append((parts[4], shared, sizes))
        elif parts[-1] == "kB":
            sizes[parts[0][:-1]] = int(parts[1]) * 1024
    return found


def locked_files(found):
    """Bytes of locked pages of files among `mappings`. `Locked` also has the pages a private mapping
    has written, which are anonymous memory."""
    return sum(max(0, sizes.get("Locked", 0) - sizes.get("Anonymous", 0)) for _, shared, sizes in found if not shared)


def shared_memory(found, buffers):
    """Bytes of shared memory among `mappings`, without the `buffers`: each page is split between the
    processes that map it."""
    return sum(max(0, sizes.get("Pss", 0) - sizes.get("Anonymous", 0))
               for inode, shared, sizes in found if shared and inode not in buffers)


def available_ram():
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


class Memory(threading.Thread):
    """Samples the VRAM in use on each card, and the RAM of the process tree of `pid`."""

    RAM = {"RssAnon": "anonymous", "RssShmem": "shared", "VmSwap": "swap", "HugetlbPages": "huge", "RssFile": "files"}
    # The kernel walks all pages of a process to write its smaps, so it is read this seldom for locked files.
    LOCKED_SECONDS = 10.0

    def __init__(self, pid, seconds=1.0, available_before=None):
        super().__init__(daemon=True)
        self.pid, self.seconds = pid, seconds
        self.vram, self.ram, self.samples = {}, None, 0
        self.available_before, self.available = available_before, []
        self.locked = {}
        self.stopped = threading.Event()

    def tree(self):
        parents = {}
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    # The name in brackets may hold spaces and brackets of its own.
                    stat = pathlib.Path(f"/proc/{entry}/stat").read_text().rpartition(")")[2].split()
                    parents[int(entry)] = int(stat[1])
                except (OSError, IndexError):
                    pass
        found = [self.pid] if self.pid in parents else []
        for pid in found:
            found.extend(child for child, parent in parents.items() if parent == pid)
        return found

    def mappings(self, pid):
        return mappings(pathlib.Path(f"/proc/{pid}/smaps").read_text(),
                        tmpfs_devices(pathlib.Path(f"/proc/{pid}/mountinfo").read_text()))

    def locked_files(self, pid, locked):
        """The locked pages of files of a process whose status tells `locked` bytes. Read again when
        that changes, and now and then: the pages of a file being locked come in one by one."""
        if not locked:
            return 0
        before, when, size = self.locked.get(pid, (None, 0.0, 0))
        if locked != before or time.monotonic() - when > self.LOCKED_SECONDS:
            size = locked_files(self.mappings(pid))
            self.locked[pid] = locked, time.monotonic(), size
        return size

    def look_ram(self):
        now = dict.fromkeys([*self.RAM.values(), "locked"], 0)
        shared, buffers = {}, {}
        for pid in self.tree():
            try:
                status = pathlib.Path(f"/proc/{pid}/status").read_text()
                own = driver_buffers(pathlib.Path(f"/proc/{pid}/maps").read_text())
                sizes = {name: int(value.split()[0]) * 1024 for name, _, value in
                         (line.partition(":") for line in status.splitlines()) if name in self.RAM or name == "VmLck"}
                now["locked"] += self.locked_files(pid, sizes.get("VmLck", 0))
            except OSError:
                continue
            for name, kind in self.RAM.items():
                if kind != "shared":
                    now[kind] += sizes.get(name, 0)
            shared[pid] = sizes.get("RssShmem", 0)
            buffers.update(own)
        if sum(1 for size in shared.values() if size) < 2:
            # The resident part of the buffers is in RssShmem, so the larger of the two.
            now["shared"] = max(sum(shared.values()), sum(buffers.values()))
        else:
            # Several processes may map the same memory, and RssShmem has it once for each.
            now["shared"] = sum(buffers.values())
            for pid in [pid for pid, size in shared.items() if size]:
                try:
                    now["shared"] += shared_memory(self.mappings(pid), buffers)
                except OSError:
                    pass
        now["files"] = max(0, now["files"] - now["locked"])
        now["held"] = sum(value for name, value in now.items() if name != "files")
        if self.ram is None:
            self.ram = {"peak": now, "with_files_peak": 0}
        if now["held"] > self.ram["peak"]["held"]:
            self.ram["peak"] = now
        self.ram["with_files_peak"] = max(self.ram["with_files_peak"], now["held"] + now["files"])

    def look_vram(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return
        for line in out.splitlines():
            index, name, used = (part.strip() for part in line.split(","))
            if used.isdigit():
                card = self.vram.setdefault(index, {"name": name, "peak_mib": 0})
                card["peak_mib"] = max(card["peak_mib"], int(used))

    def look(self):
        if self.pid:
            self.look_ram()
            self.available.append(available_ram())
        self.look_vram()
        self.samples += 1

    def run(self):
        while not self.stopped.is_set():
            self.look()
            self.stopped.wait(self.seconds)

    def stop(self):
        self.stopped.set()
        self.join()
        before = self.available_before
        fell = (self.available[0] if before is None else before) - min(self.available) if self.available else None
        return {"vram": self.vram, "ram": self.ram, "samples": self.samples,
                "available_fell": fell, "available_fell_with_load": before is not None}


def union(spans):
    """The spans (from, to) sorted, with those that touch joined."""
    joined = []
    for start, end in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return joined


def overlap(start, end, spans):
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def reading(record):
    """When the request's prompt waited for its first token: in the server's queue or being read. The
    client cannot tell the two apart."""
    return record["sent"], record["text"][0][0] if record["text"] else record["ended"]


def reply_speeds(records):
    """Seconds and tokens of all replies while another request waited for its first token, and else.

    A part of a stream can hold several tokens, so the reply's tokens are spread over its parts by
    their characters, and a part's tokens over the time since the part before."""
    beside, alone = [0.0, 0.0], [0.0, 0.0]
    for record in records:
        if "error" in record:
            continue
        others = union(reading(other) for other in records if other is not record)
        each = record["written"] / sum(chars for _, chars in record["text"])
        for (before, _), (now, chars) in zip(record["text"], record["text"][1:]):
            share = overlap(before, now, others) / (now - before) if now > before else 0.0
            for sums, part in ((beside, share), (alone, 1.0 - share)):
                sums[0] += part * (now - before)
                sums[1] += part * chars * each
    return beside, alone


def summarize(records, turns_planned):
    good = [r for r in records if "error" not in r]
    summary = {
        "turns_planned": turns_planned,
        "turns_finished": len(good),
        "failed": [{k: r[k] for k in ("agent", "turn", "error")} for r in records if "error" in r],
        "not_finished": turns_planned - len(records),
        "other_length": [{k: r[k] for k in ("agent", "turn", "asked", "written", "finish")}
                         for r in good if r["written"] != r["asked"]],
        "replies_with_thinking": sum(1 for r in good if r["thinking"]),
    }
    if not good:
        return summary
    seconds = max(r["text"][-1][0] for r in good) - min(r["sent"] for r in records)
    first = [r["text"][0][0] - r["sent"] for r in good]
    gaps = [(now - before, r["agent"], r["turn"])
            for r in good for (before, _), (now, _) in zip(r["text"], r["text"][1:])]
    gap = max(gaps, default=(0.0, 0, 0))
    told = [r for r in good if r["cached"] is not None]
    beside, alone = reply_speeds(records)
    # No request reads and writes at once, so where the two unions meet they are of two requests.
    written = union((r["text"][0][0], r["text"][-1][0]) for r in good)
    both = sum(overlap(start, end, written) for start, end in union(map(reading, records)))
    summary.update({
        "seconds": seconds,
        "turns_a_minute": len(good) * 60 / seconds,
        "tokens_written": sum(r["written"] for r in good),
        "tokens_a_second": sum(r["written"] for r in good) / seconds,
        "prompt_tokens": sum(r["prompt"] for r in good),
        "longest_prompt": max(r["prompt"] for r in good),
        "cached_tokens": sum(r["cached"] for r in told) if len(told) == len(good) else None,
        "first_token_median": statistics.median(first),
        "first_token_worst": max(first),
        "seconds_of_both": both,
        "reply_beside_reading": {"seconds": beside[0], "tokens": beside[1]},
        "reply_without_reading": {"seconds": alone[0], "tokens": alone[1]},
        "longest_gap": {"seconds": gap[0], "agent": gap[1], "turn": gap[2]},
    })
    return summary


def speed(sums):
    """Tokens a second of one reply, or why there is no number."""
    if sums["seconds"] < 1.0:
        return f"not measured (only {sums['seconds']:.1f} s of replies)"
    return f"{sums['tokens'] / sums['seconds']:.1f} tokens/s (over {sums['seconds']:.0f} s of replies)"


def table(summary, memory):
    rows = [("turns finished", f"{summary['turns_finished']} of {summary['turns_planned']}")]
    if summary["turns_finished"]:
        cached = summary["cached_tokens"]
        rows += [
            ("run, first send to last token", f"{summary['seconds']:.1f} s"),
            ("turns a minute", f"{summary['turns_a_minute']:.2f}"),
            ("tokens written a second", f"{summary['tokens_a_second']:.1f} ({summary['tokens_written']} tokens)"),
            ("prompt tokens sent", f"{summary['prompt_tokens']} (longest prompt {summary['longest_prompt']})"),
            ("of them from the cache", "the server does not tell" if cached is None
             else f"{cached} ({100 * cached / max(1, summary['prompt_tokens']):.1f} %)"),
            ("time to first token", f"median {summary['first_token_median']:.2f} s, worst {summary['first_token_worst']:.2f} s"),
            ("a prompt waits beside a reply", f"{summary['seconds_of_both']:.1f} s of the run"),
            ("one reply, another prompt waits", speed(summary["reply_beside_reading"])),
            ("one reply, no other prompt waits", speed(summary["reply_without_reading"])),
            ("longest gap in a stream", "{seconds:.2f} s (agent {agent}, turn {turn})".format(**summary["longest_gap"])),
        ]
    for index, card in sorted(memory["vram"].items()):
        rows.append((f"peak VRAM, card {index}", f"{card['peak_mib']} MiB in use by all ({card['name']})"))
    if not memory["vram"]:
        rows.append(("peak VRAM", "not measured (no nvidia-smi)"))
    if memory["ram"] and memory["ram"]["peak"]["held"]:
        gib = {name: value / 2**30 for name, value in memory["ram"]["peak"].items()}
        rows.append(("peak RAM of the server", "{held:.2f} GiB: anonymous {anonymous:.2f}, shared and page-locked "
                     "{shared:.2f}, locked files {locked:.2f}, huge pages {huge:.2f}, swap {swap:.2f}".format(**gib)))
        rows.append(("peak RAM with mapped files", f"{memory['ram']['with_files_peak'] / 2**30:.2f} GiB: for a mixture of "
                     "experts compare this one, an engine may keep experts in mapped files"))
        rows.append(("the machine's available RAM fell", f"{memory['available_fell'] / 2**30:.2f} GiB "
                     + ("since before the server started" if memory["available_fell_with_load"] else
                        "during the run, without what the server took before it (see --available-before)")))
    else:
        rows.append(("peak RAM of the server", "not measured (no --pid, or no such process)"))
    lines = [f"{name:<35}{value}" for name, value in rows]
    if summary["replies_with_thinking"]:
        lines.append(f"NOTE: {summary['replies_with_thinking']} replies hold thinking: this server did not switch it off.")
    other = summary["other_length"]
    if other:
        lines.append(f"NOTE: {len(other)} replies have another length than asked for, so the work is not the same as "
                     "another engine's:")
        lines += [f"  agent {r['agent']} turn {r['turn']}: {r['written']} of {r['asked']} tokens ({r['finish']})"
                  for r in other[:8]]
        if len(other) > 8:
            lines.append(f"  and {len(other) - 8} more")
    if summary["failed"] or summary["not_finished"]:
        lines.append(f"FAILED: {len(summary['failed'])} requests failed and {summary['not_finished']} were not finished or never sent. "
                     "The numbers above are of the others and compare with nothing.")
        lines += [f"  agent {r['agent']} turn {r['turn']}: {r['error']}" for r in summary["failed"]]
    return "\n".join(lines)


def json_object(text):
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return value


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="without /v1")
    parser.add_argument("--api-key", metavar="KEY", default=os.environ.get("AGENT_LOAD_API_KEY"),
                        help="sent as a bearer token; without it AGENT_LOAD_API_KEY of the environment")
    parser.add_argument("--model", help="the first of /v1/models if not given")
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--reply-tokens", type=int, default=128, help="mean length of a reply")
    parser.add_argument("--tool-chars", type=int, default=7000, help="characters of a tool output")
    parser.add_argument("--tool-seconds", type=float, default=1.0, help="between a reply and the next request")
    parser.add_argument("--stagger", type=float, default=3.0, help="seconds between the starts of the agents")
    parser.add_argument("--tag", help="the run tag of the system prompt; an earlier run's finds its cache")
    parser.add_argument("--body", type=json_object, default={},
                        help="a JSON object of more members of each request; null takes one of the tool's own out")
    parser.add_argument("--warm", action="store_true", help="send one short request before the run")
    parser.add_argument("--pid", type=int, help="the server's process, for its RAM")
    parser.add_argument("--available-before", type=int, metavar="KB",
                        help="MemAvailable of /proc/meminfo from before the server started, for the check on its RAM")
    parser.add_argument("--timeout", type=float, default=900, help="seconds for a whole request")
    parser.add_argument("--json", type=pathlib.Path, help="write everything measured to this file")
    args = parser.parse_args(argv)
    if min(args.agents, args.turns, args.reply_tokens) < 1 or args.tool_chars < 100:
        parser.error("--agents, --turns and --reply-tokens must be at least 1, --tool-chars at least 100")
    if min(args.tool_seconds, args.stagger) < 0:
        parser.error("--tool-seconds and --stagger cannot be negative")
    if args.available_before is not None and not args.pid:
        parser.error("--available-before needs --pid")
    if args.json and not args.json.parent.is_dir():
        parser.error(f"--json: there is no directory {args.json.parent}")
    return args


def load_average():
    return [round(value, 2) for value in os.getloadavg()]


def main(argv=None):
    args = arguments(argv)
    # Eight digits each time, so that one tag takes as many tokens as another.
    tag = args.tag or f"{random.SystemRandom().randrange(10**8):08d}"
    agents = plan(args)
    system = system_prompt(tag)
    work = work_id(args, agents)
    try:
        server = Server(args.url, args.timeout, args.model, args.api_key)
    except Exception as error:  # noqa: BLE001
        print(f"no server at {args.url}: {error}", file=sys.stderr)
        return 1
    print(f"model {server.model}, {args.agents} agents, {args.turns} turns each, work {work}, tag {tag}"
          + (f", with {json.dumps(args.body)}" if args.body else ""), flush=True)
    if args.warm:
        warm = server.stream([{"role": "user", "content": f"Warm-up {tag}. Count from one to twenty."}], 16,
                             args.body, time.monotonic())
        if "error" in warm:
            print(f"the warm-up FAILED: {warm['error']}", file=sys.stderr)
            return 1

    load = [load_average()]
    before = args.available_before
    memory = Memory(args.pid, available_before=None if before is None else before * 1024)
    memory.look()
    memory.start()
    records = []
    begun = time.monotonic()
    threads = [threading.Thread(target=run_agent, daemon=True,
                                args=(server, args, system, agent, work_of, begun, records))
               for agent, work_of in enumerate(agents)]
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        print("STOPPED before the end: what follows is of the replies that were whole by then.")
    used = memory.stop()
    load.append(load_average())

    # A copy: after a stop the agents' threads still run until the process ends.
    records = sorted(records, key=lambda r: (r["agent"], r["turn"]))
    summary = summarize(records, args.agents * args.turns)
    print(table(summary, used))
    print(f"{'load average, before and after':<35}{load[0][0]} and {load[1][0]}")
    if args.json:
        setup = {name: value for name, value in vars(args).items() if name not in ("json", "api_key")}
        args.json.write_text(json.dumps({
            "setup": setup | {"model": server.model, "tag": tag, "work": work, "load_average": load},
            "summary": summary, "memory": used, "requests": records}, ensure_ascii=False, indent=1))
    return 1 if summary["failed"] or summary["not_finished"] else 0


if __name__ == "__main__":
    sys.exit(main())
