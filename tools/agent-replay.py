#!/usr/bin/env python3
"""Replays an agent's session against an Ares server and says what the prompt cache wrote to the
drive in each turn, with the turn's times beside it.

The session: a system prompt and a task, then turns that each add the reply and a tool's output
(pieces of this repository's source files, in a fixed order), as an agent's harness does. Every
`--side-every` turns a short side request (a title for the session) runs between two turns, as
harnesses send them. Requests run one at a time, at temperature 0, with `--max-tokens` tokens.

After every request the script reads `/metrics` and prints a line: the turn, the prompt's tokens
and those from the cache, the server's times of the prompt and of the reply, the turn's wall
time, and what the prompt cache wrote to the drive, read from it and dropped from RAM unwritten
since the line before. At the end it waits until the writer is idle and prints the sums.
`--csv FILE` keeps the lines.

The server must run with `--cache <DIR>`; nothing here touches the directory.

    tools/agent-replay.py --url http://127.0.0.1:19510 --turns 50 --csv run.csv
"""

import argparse
import csv
import json
import pathlib
import sys
import time
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent

SYSTEM = (
    "You are a coding agent working in a Rust repository. You read files with the read tool, "
    "think about what you saw, and say in one or two sentences what you will look at next. "
    "Keep every answer short. Never repeat a file back."
)
TASK = (
    "Find where the prompt cache decides which pages to write to the SSD, and explain the order "
    "in which pages leave RAM. Read the files I give you one after another."
)
SIDE = "Give this session a title of at most six words. Answer with the title alone."

COUNTERS = {
    "ares_cache_ssd_written_bytes_total": "bytes",
    "ares_cache_ssd_pages_written_total": "pages",
    "ares_cache_ssd_checkpoints_written_total": "checkpoints",
    "ares_cache_ssd_read_bytes_total": "read",
    "ares_cache_ram_pages_dropped_total": "dropped",
    "ares_cache_ssd_pending": "pending",
}
# The counters each line gives as the difference since the line before.
DELTAS = ("bytes", "pages", "checkpoints", "read", "dropped")


def delta(row, after, before):
    for name in DELTAS:
        key = "bytes_read" if name == "read" else "pages_dropped" if name == "dropped" else f"{name}_written"
        row[key] = int(after[name] - before[name])


def tool_outputs(chars):
    """Pieces of about `chars` characters of the repository's Rust sources, in a fixed order."""
    files = sorted((REPO / "crates").glob("*/src/**/*.rs"))
    for path in files:
        text = path.read_text(errors="replace")
        for start in range(0, len(text), chars):
            piece = text[start : start + chars]
            if len(piece) >= chars // 4:
                yield f"{path.relative_to(REPO)} (from character {start}):\n{piece}"


def post(url, body, timeout):
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def metrics(url):
    with urllib.request.urlopen(f"{url}/metrics", timeout=30) as response:
        text = response.read().decode()
    found = {name: 0.0 for name in COUNTERS.values()}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            name = parts[0].split("{")[0]
            if name in COUNTERS:
                found[COUNTERS[name]] += float(parts[1])
    return found


def ask(args, messages):
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": False,
    }
    begun = time.monotonic()
    reply = post(f"{args.url}/v1/chat/completions", body, args.timeout)
    wall = time.monotonic() - begun
    usage = reply.get("usage", {})
    timings = reply.get("timings", {})
    content = reply["choices"][0]["message"].get("content") or ""
    return content, {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "prompt_ms": timings.get("prompt_ms", 0.0),
        "predicted_ms": timings.get("predicted_ms", 0.0),
        "wall_s": round(wall, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:19510")
    parser.add_argument("--model", default="default")
    parser.add_argument("--turns", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--tool-chars", type=int, default=6000, help="characters of a tool output")
    parser.add_argument("--side-every", type=int, default=10, help="0: no side requests")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--csv", type=pathlib.Path)
    args = parser.parse_args()

    outputs = tool_outputs(args.tool_chars)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK + "\n\n" + next(outputs)},
    ]
    rows = []
    before = metrics(args.url)
    for turn in range(1, args.turns + 1):
        content, row = ask(args, messages)
        after = metrics(args.url)
        row.update(kind="turn", turn=turn)
        delta(row, after, before)
        before = after
        rows.append(row)
        print(json.dumps(row), flush=True)
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": "Tool output:\n" + next(outputs)})
        if args.side_every and turn % args.side_every == 0:
            side = [{"role": "user", "content": SIDE + "\n\n" + TASK}]
            _, row = ask(args, side)
            after = metrics(args.url)
            row.update(kind="side", turn=turn)
            delta(row, after, before)
            before = after
            rows.append(row)
            print(json.dumps(row), flush=True)

    # What the writer still had.
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and metrics(args.url)["pending"] > 0:
        time.sleep(0.5)
    after = metrics(args.url)
    tail = {"kind": "tail"}
    delta(tail, after, before)
    rows.append(tail)
    turns = [r for r in rows if r["kind"] == "turn"]
    total = sum(r["bytes_written"] for r in rows)
    summary = {
        "turns": len(turns),
        "bytes_written": total,
        "bytes_per_turn": round(total / max(1, len(turns))),
        "pages_written": sum(r.get("pages_written", 0) for r in rows),
        "checkpoints_written": sum(r.get("checkpoints_written", 0) for r in rows),
        "bytes_read": sum(r.get("bytes_read", 0) for r in rows),
        "pages_dropped": sum(r.get("pages_dropped", 0) for r in rows),
        "cached_tokens": sum(r.get("cached_tokens", 0) for r in rows),
        "wall_s": round(sum(r.get("wall_s", 0) for r in rows if r["kind"] != "tail"), 2),
        "prompt_ms": round(sum(r["prompt_ms"] for r in turns), 1),
        "last_prompt_tokens": turns[-1]["prompt_tokens"] if turns else 0,
    }
    print(json.dumps({"summary": summary}), flush=True)
    if args.csv:
        fields = sorted({key for row in rows for key in row})
        with args.csv.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
