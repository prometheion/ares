#!/usr/bin/env python3
"""Merge router_fit layer JSONs and write the summary and markdown tables.

Usage:
  router_tables.py --merge DIR [--out SUMMARY.json] [--tables FILE] [--model NAME]

Standard library only. `DIR` holds the layer-*.json files `router_fit.py`
wrote. The summary pools them; `--tables` writes the page's tables: generated
rows lead (a, c, d, f64, untrained shares), kinds apart, prompt rows second,
and the margin curve with the judging precision beside the target.
"""
import argparse
import glob
import json
import os


def merge_metrics(a, b):
    for key, value in b.items():
        if isinstance(value, dict):
            a.setdefault(key, {})
            merge_metrics(a[key], value)
        elif isinstance(value, list):
            if key not in a:
                a[key] = list(value)
            else:
                a[key] = [x + y for x, y in zip(a[key], value)]
        else:
            a[key] = a.get(key, 0) + value


def merge_dir(dirpath, name):
    layers = [
        json.load(open(p)) for p in sorted(glob.glob(os.path.join(dirpath, "layer-*.json")))
    ]
    if not layers:
        raise ValueError(f"no layer-*.json files in {dirpath}")
    agg = {}
    kept = {}
    pairs = {}
    bytes_tot = {"dense": 0, "rank16": 0, "rank64": 0}
    N = E = K = 0
    for layer in layers:
        N, E, K = layer["n_embd"], layer["experts"], layer["used"]
        for p in layer["pairs"]:
            d = str(int(p["d"]))
            kept.setdefault(d, [0, 0])
            pairs[d] = pairs.get(d, 0) + 1
            kept[d][0] += int(p["kept_d"])
            kept[d][1] += int(p["kept_e"])
            if p["kept_d"]:
                for key in bytes_tot:
                    bytes_tot[key] += p["bytes"][key]
            for var, groups in p["metrics"].items():
                agg.setdefault(d, {}).setdefault(var, {})
                for g, m in groups.items():
                    agg[d][var].setdefault(g, {})
                    merge_metrics(agg[d][var][g], m)
    return {
        "name": name,
        "layers": len(layers),
        "n_embd": N,
        "experts": E,
        "used": K,
        "kept": {d: kept[d] for d in sorted(kept, key=int)},
        "pairs": {d: pairs[d] for d in sorted(pairs, key=int)},
        "bytes": bytes_tot,
        "agg": agg,
    }


def pct(a, b):
    return float("nan") if b == 0 else 100.0 * a / b


def aggregate_variant(s, d, var, split, kinds):
    tot_cp = tot_f = tot_n = tot_u = 0
    for kind in kinds:
        m = s["agg"][str(d)][var].get(f"{kind}-{split}")
        if m is None:
            continue
        tot_cp += m["cold_picks"]
        tot_f += m["found"][0]
        tot_n += m["named"][0]
        tot_u += m["used"][0]
    return tot_cp, tot_f, tot_n, tot_u


def aggregate_curve(s, d, split, kinds, i):
    cp = f = n = u = w = rows = 0
    for kind in kinds:
        m = s["agg"][str(d)]["d"].get(f"{kind}-{split}")
        if m is None:
            continue
        cp += m["curve"]["picks"]
        f += m["curve"]["found"][i]
        n += m["curve"]["named"][i]
        u += m["curve"]["used"][i]
        w += m["curve"]["waste_bytes"][i]
        rows += m["curve"]["rows"]
    waste = w * s["pairs"][str(d)] / max(1, rows) / 1e6
    return cp, f, n, u, waste


def untrained_share(values, metric):
    a_cp, a_f, a_n, a_u = values["a"]
    c_cp, c_f, c_n, c_u = values["c"]
    d_cp, d_f, d_n, d_u = values["d"]
    if metric == "r":
        a, c, df = a_f / a_cp, c_f / c_cp, d_f / d_cp
    else:
        a, c, df = a_u / a_n, c_u / c_n, d_u / d_n
    gain = df - a
    return float("nan") if gain == 0 else 100.0 * (c - a) / gain


def variant_block(s, split, label, kinds, vars4, K):
    out = [
        label,
        "",
        "| d | "
        + " | ".join(vars4)
        + " | untrained recall | untrained precision |",
        "|---|" + "---|" * (len(vars4) + 2),
    ]
    for d in sorted(s["agg"], key=int):
        values = {}
        cells = []
        for v in vars4:
            values[v] = aggregate_variant(s, d, v, split, kinds)
            cp, f, n, u = values[v]
            cells.append(f"{pct(f, cp):.1f}/{pct(u, n):.1f}")
        out.append(
            f"| {d} | "
            + " | ".join(cells)
            + f" | {untrained_share(values, 'r'):.0f} % | {untrained_share(values, 'p'):.0f} % |"
        )
    out.append("")
    return out


def table_lines(s):
    out = []
    K = s["used"]
    title = {"35b": "Qwen4-35B-A3B Q6_K", "flash": "Qwen3.8-Flash-Next IQ2_XS"}.get(
        s["name"], s["name"]
    )
    out.append(f"## {title}")
    out.append("")
    kinds = sorted(
        {
            g[: -len("-prompt")]
            for d in s["agg"]
            for v in s["agg"][d]
            for g in s["agg"][d][v]
            if g.endswith("-prompt")
        }
    )
    vars4 = ["a", "c", "d", "f64"]
    out.extend(
        variant_block(
            s,
            "gen",
            f"Generated rows (decode) lead: K = {K} named, all judging texts pooled "
            "(share of missing picks named / share of named cold experts picked, %):",
            kinds,
            vars4,
            K,
        )
    )
    out.append(f"By kind, retained d, K = {K} named (G named/picked %, then P named/picked %):")
    out.append("")
    out.append("| d | " + " | ".join(kinds) + " |")
    out.append("|---|" + "---|" * len(kinds))
    for d in sorted(s["agg"], key=int):
        cells = []
        for kind in kinds:
            parts = []
            for split in ("gen", "prompt"):
                m = s["agg"][str(d)]["d"].get(f"{kind}-{split}")
                if m is None:
                    parts.append("--")
                else:
                    parts.append(
                        f"{pct(m['found'][0], m['cold_picks']):.1f}/{pct(m['used'][0], m['named'][0]):.1f}"
                    )
            cells.append(f"G {parts[0]}; P {parts[1]}")
        out.append(f"| {d} | " + " | ".join(cells) + " |")
    out.append("")
    out.extend(
        variant_block(
            s,
            "prompt",
            f"Prompt rows second (a prompt reads an expert once for many rows): K = {K} named, "
            "all judging texts pooled (share of missing picks named / share of named cold experts picked, %):",
            kinds,
            vars4,
            K,
        )
    )
    out.append(
        "Margin curve of retained d: bar from out-of-fold fitting logits, prompt and generated apart; "
        "cell is G named % / picked % / wasted MB per token; P likewise (target precision 50, 35, 20 %). "
        "The bars are out of fold, but the two fitting texts of a kind are folds of each other, so on "
        "kinds the fit never saw the judged precision of d stays below its target at d>=2 (35B decode "
        "36, 30, 30 % at the 50 % target for d=2, 3, 4, against 56, 58, 48 % for plain c); compare "
        "rows by the picked column, not by the target:"
    )
    out.append("")
    out.append("| d | 50% | 35% | 20% |")
    out.append("|---|---|---|---|")
    for d in sorted(s["agg"], key=int):
        cells = []
        for i in range(3):
            parts = []
            for split in ("gen", "prompt"):
                cp, f, n, u, waste = aggregate_curve(s, d, split, kinds, i)
                parts.append(
                    f"{split[0].upper()} {pct(f, cp):.1f}/{pct(u, n):.1f}/{waste:.1f}"
                )
            cells.append("; ".join(parts))
        out.append(f"| {d} | " + " | ".join(cells) + " |")
    out.append("")
    kp = s["kept"]
    pp = s["pairs"]
    out.append(
        "Pairs kept (d): "
        + ", ".join(f"d={d}: {kp[d][0]}/{pp[d]}" for d in sorted(kp, key=int))
        + "."
    )
    out.append(
        f"Correction files for kept d pairs: dense f32 {s['bytes']['dense']/1e6:.0f} MB; "
        f"rank 16 factored {s['bytes']['rank16']/1e6:.1f} MB; "
        f"rank 64 factored {s['bytes']['rank64']/1e6:.1f} MB."
    )
    out.append("")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merge", required=True, dest="dirpath", metavar="DIR")
    p.add_argument("--out")
    p.add_argument("--tables")
    p.add_argument("--model")
    args = p.parse_args()
    name = args.model or os.path.basename(os.path.normpath(args.dirpath))
    summary = merge_dir(args.dirpath, name)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1)
    if args.tables:
        with open(args.tables, "w") as f:
            f.write("\n".join(table_lines(summary)) + "\n")


if __name__ == "__main__":
    main()
