#!/usr/bin/env python3
"""What each format of K and V costs a model in quality: the divergence of its logits from those
with K and V in f16, K and V apart and together, for every kind of text.

It runs the engine's own development tools, built before:

    cargo build --release -p ares-model --example qwen4exp_run --example qwen35_run

`qwen4exp_run --divergence` for a mixture, `qwen35_run --quality` for a dense model. `--texts` is a
directory of `*.txt`, one for each kind of text (prose, code, German, tool output); a mixture reads
each to every `--depths` (long ones matter: a rounding adds up over the cells a row reads) and
compares the logits of the rows behind it. The reference reads the same tokens with f16 for both.

    tools/kv-formats.py --tool target/release/examples/qwen4exp_run --model FILE.gguf --texts DIR \\
        --out DIR --depths 2000,16000,60000 -- --devices 0 --ram-gib 8

What stands behind `--` goes to the tool as it is. The result is a line for each pair of formats and
text on the screen and in `OUT/table.tsv`. An arm whose files are there already is not run again.
The error of attention itself, for formats the engine does not have, is the work of
`crates/quant/tools/kv_real` (`--set floats`).
"""

import argparse
import pathlib
import re
import subprocess
import sys

FORMATS = ["q8", "q7", "q6", "q5", "q4"]


def pairs(formats, which):
    """The pairs to run: each format on K alone, on V alone and on both."""
    out = []
    for f in formats:
        out += [(f, "f16")] * ("k" in which) + [("f16", f)] * ("v" in which)
        out += [(f, f)] * ("b" in which)
    return out


def run(command, log):
    with open(log, "w") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        sys.exit(f"{command[0]} ended with {code}: see {log}")


def mixture(args, rest, texts):
    """Yields (pair, text and depth, mean KL, its 90th percentile, rows with the same pick in %)."""
    depths = [int(d) for d in args.depths.split(",")]
    base = [args.tool, "--model", args.model]

    def arm(k, v):
        out = args.out / f"{k}-{v}"
        if not list(out.glob("*.logits")):
            out.mkdir(parents=True, exist_ok=True)
            command = [*base, *rest, "--kv", f"{k},{v}", "--cells", str(max(depths) + 1024),
                       "--text-file", ",".join(map(str, texts)), "--decode-at", args.depths,
                       "--div-steps", str(args.steps), "--generate", "0",
                       "--divergence", str(out)]
            run(command, args.out / f"{k}-{v}.log")
        return out

    reference = arm("f16", "f16")
    line = re.compile(r"^(\S+)\.logits: (\d+) rows, KL mean (\S+) median \S+ p90 (\S+) max \S+; "
                      r"top-1 the same in \d+ \(([\d.]+) %\)", re.M)
    for k, v in args.pairs:
        out = subprocess.run([*base, "--compare", f"{reference},{arm(k, v)}"],
                             capture_output=True, text=True)
        found = line.findall(out.stdout)
        if not found:
            sys.exit(f"no comparison of {k},{v}: {out.stdout[-500:]}{out.stderr[-500:]}")
        for name, _, mean, p90, same in found:
            yield (k, v), name, float(mean), float(p90), float(same)


def dense(args, rest, texts):
    """The same from `qwen35_run --quality`, whose `.against` files hold a row's KL and margin."""
    import array
    import math

    def arm(k, v, against=None):
        out = args.out / f"{k}-{v}"
        if not list(out.glob("*.rows")):
            out.mkdir(parents=True, exist_ok=True)
            command = [args.tool, "--model", args.model, *rest, "--kv", f"{k},{v}", "--quality",
                       str(args.texts), "--quality-out", str(out)]
            run(command + (["--against", str(against)] if against else []),
                args.out / f"{k}-{v}.log")
        return out

    reference = arm("f16", "f16")
    for k, v in args.pairs:
        out = arm(k, v, reference)
        for text in texts:
            rows = array.array("f", (out / f"{text.stem}.against").read_bytes())
            kl = sorted(rows[0::2])
            same = sum(math.isnan(m) for m in rows[1::2])
            yield ((k, v), text.stem, sum(kl) / len(kl), kl[int(0.9 * (len(kl) - 1))],
                   100 * same / len(kl))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tool", required=True, help="qwen4exp_run or qwen35_run")
    parser.add_argument("--model", required=True)
    parser.add_argument("--texts", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--formats", default=",".join(FORMATS))
    parser.add_argument("--sides", default="kvb", help="k alone, v alone, b both")
    parser.add_argument("--depths", default="2000,16000", help="a mixture's, in tokens")
    parser.add_argument("--steps", type=int, default=32, help="a mixture's steps of 8 rows a depth")
    parser.add_argument("rest", nargs="*", help="for the tool, behind --")
    args = parser.parse_args()
    args.pairs = pairs(args.formats.split(","), args.sides)
    texts = sorted(args.texts.glob("*.txt"))
    if not texts:
        sys.exit(f"no *.txt in {args.texts}")
    args.out.mkdir(parents=True, exist_ok=True)
    kind = dense if "qwen35" in pathlib.Path(args.tool).name else mixture
    with open(args.out / "table.tsv", "w") as table:
        head = ("K", "V", "text", "mean KL", "p90", "same pick, %")
        print(*head, sep="\t", file=table)
        print("| " + " | ".join(head) + " |\n| --- | --- | --- | ---: | ---: | ---: |")
        for (k, v), text, mean, p90, same in kind(args, args.rest, texts):
            print(k, v, text, mean, p90, same, sep="\t", file=table, flush=True)
            print(f"| {k} | {v} | {text} | {mean:.2e} | {p90:.2e} | {same:.1f} |", flush=True)


if __name__ == "__main__":
    main()
