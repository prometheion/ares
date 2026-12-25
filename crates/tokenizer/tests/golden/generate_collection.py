#!/usr/bin/env python3
"""Write collection.txt: what llama.cpp makes of the conversations in collection_requests.jsonl
with each template of ../templates.

    python3 -I tests/golden/generate_collection.py --reftpl PATH/reftpl [--show TEMPLATE LABEL]

reftpl is tools/reference/reftpl, built from the llama.cpp revision that ../templates/README.md
names. The file has one line per template: its name, and for each conversation, in the order of
the requests, the FNV-1a hash (64 bits) of the prompt or `-` where the template refuses the
conversation, separated by tabs. The date of today, which some templates write, counts as
`<date>` in the forms the templates give it. A template that asks `strftime_now is defined` is told
no, as this crate tells it. --show prints one prompt instead.
"""

import argparse
import json
import os
import subprocess
import time

DATES = ("%Y-%m-%d", "%d %b %Y", "%B %d, %Y")


def fnv1a(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reftpl", required=True)
    parser.add_argument("--show", nargs=2)
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    requests = [json.loads(line) for line in open(os.path.join(here, "collection_requests.jsonl"), encoding="utf8")]
    folder = os.path.join(here, "..", "templates")
    names = sorted(name for name in os.listdir(folder) if name.endswith(".jinja"))
    lines = []
    for name in names:
        template = open(os.path.join(folder, name), encoding="utf8", newline="").read()
        template = template.replace("strftime_now is defined", "false")
        text = "".join(json.dumps({**request, "template": template}) + "\n" for request in requests)
        out = subprocess.run([args.reftpl], input=text, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        results = [json.loads(line) for line in out.stdout.split("\n") if line]
        assert len(results) == len(requests), f"{name}: {len(results)} results"
        fields = [name]
        for request, result in zip(requests, results):
            if args.show == [name, request["label"]]:
                print(result.get("ok", result.get("error")))
                return
            if "ok" not in result:
                fields.append("-")
                continue
            prompt = result["ok"]
            for form in DATES:
                prompt = prompt.replace(time.strftime(form), "<date>")
            fields.append(f"{fnv1a(prompt.encode('utf8')):016x}")
        lines.append("\t".join(fields))
    with open(os.path.join(here, "collection.txt"), "w", encoding="utf8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"{len(lines)} templates, {len(requests)} conversations")


if __name__ == "__main__":
    main()
