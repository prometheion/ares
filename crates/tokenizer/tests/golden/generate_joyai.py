#!/usr/bin/env python3
"""Write joyai_ids.txt: the token ids that llama.cpp gives for tests/joyai_phrases.jsonl.

    python3 -I tests/golden/generate_joyai.py --llama-tokenize PATH/llama-tokenize --model MODEL.gguf

The file has one line per phrase and mode, "name TAB mode TAB ids", where mode is
`special` (control tokens are parsed, as chat prompts need) or `plain`, and the ids
are separated by spaces. Both modes use `--no-bos`, as the tests do.

The model may be a DeepSeek-V4.1 metadata-only first part, but llama.cpp refuses a
split GGUF whose other parts are missing: for such a header pass a copy with the same
metadata and `split.count` set to 1 (the tests read the original header). Run with
CUDA_VISIBLE_DEVICES set to the empty string if the build has a GPU backend, since
only the vocabulary is read.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile


def tokenize(binary, model, text, parse_special):
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(text.encode("utf-8"))
        path = f.name
    try:
        command = [binary, "-m", model, "--ids", "--no-escape", "--log-disable", "--no-bos", "-f", path]
        if not parse_special:
            command.append("--no-parse-special")
        out = subprocess.run(
            command, check=True, capture_output=True, text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        ).stdout.strip()
    finally:
        os.unlink(path)
    if not (out.startswith("[") and out.endswith("]")):
        sys.exit(f"unexpected output {out[:80]!r}")
    inner = out[1:-1].strip()
    return [int(x) for x in inner.split(",")] if inner else []


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama-tokenize", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="joyai_ids.txt")
    args = parser.parse_args()
    phrases_path = os.path.join(here, "..", "joyai_phrases.jsonl")
    lines = []
    with open(phrases_path, encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            phrase = json.loads(raw)
            name, text = phrase["name"], phrase["text"]
            for mode, parse_special in (("special", True), ("plain", False)):
                ids = tokenize(args.llama_tokenize, args.model, text, parse_special)
                lines.append(f"{name}\t{mode}\t{' '.join(map(str, ids))}")
                print(f"{name} {mode}: {len(ids)} tokens", file=sys.stderr)
    with open(os.path.join(here, args.out), "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
