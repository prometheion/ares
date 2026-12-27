"""The numbers of tools/turing-kit/run.py's outputs, and the table of them in Markdown.

Each bench prints in a form of its own; one function here reads each of them. A line it does not
know is left out of the table and stays in the bench's output, which is in the archive too.
"""

import csv
import json
import re
import statistics

# The product each kind of kernel runs, which its operations are a share of.
PRODUCT = {"int8": "int8", "f16": "f16_f32", "f16h": "f16_f16", "layout-exact": "f16_f32"}


def row(kernel, case, us=None, gbs=None, tops=None, peak=None, note=""):
    return {"kernel": kernel, "case": case, "us": us, "gbs": gbs, "tops": tops, "peak": peak, "note": note}


def few_rows(text):
    shape = ""
    for line in text.splitlines():
        head = re.match(r"(\S+) (\d+x\d+) \(", line)
        if head:
            shape = f"{head[1]} {head[2]}"
        rows = re.match(r"\s+(\d+) rows: file\s+([\d.]+) us\s+([\d.]+) GB/s", line)
        if rows:
            yield row("weights, file's layout", f"{shape}, {rows[1]} rows", float(rows[2]), float(rows[3]))
            device = re.search(r"\| device\s+([\d.]+) us\s+([\d.]+) GB/s", line)
            if device:
                yield row("weights, device's layout", f"{shape}, {rows[1]} rows", float(device[1]), float(device[2]))


def prefill(text):
    # Which kernel the layout's measured table takes for a type and a number of rows: r64h sums in f16, r64f in f32.
    chosen = {}
    for ty, up_to, name in re.findall(r"^\s+(\S+) table: up to (\d+) rows fast (\S+)", text, re.M):
        chosen.setdefault(ty, []).append((int(up_to), name))
    for line in text.splitlines():
        head = re.match(r"\s+(\S+)\s+(\d+) rows \|(.*)", line)
        if not head:
            continue
        ty, rows = head[1], int(head[2])
        for path, fast, ms, tops in re.findall(r"(\S+?)(\*?)\s+([\d.]+) ms\s+\d+ rows/s\s+([\d.]+) TOPS", head[3]):
            if path == "decode":
                continue
            product, name = PRODUCT.get(path), path
            if path == "layout":
                taken = next((n for up_to, n in chosen.get(ty, []) if rows <= up_to), chosen.get(ty, [(0, "")])[-1][1])
                product, name = ("f16_f16" if taken.endswith("h") else "f16_f32"), f"layout {taken}".strip()
            yield row(f"weights, tensor cores, {name}", f"{ty}, {rows} rows", float(ms) * 1e3, tops=float(tops), peak=product, note="Ares's choice in the file's layout" if fast else "")


def cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def number(text):
    found = re.search(r"[\d.]+", text)
    return float(found[0]) if found else None


def attention(text):
    for line in text.splitlines():
        part = cells(line)
        if not line.startswith("| ") or len(part) != 10 or not re.fullmatch(r"[\d.]+", part[6]):
            continue
        case = f"{part[1]}, {part[2]} rows, {part[3]} sequences, {part[4]} cells before"
        yield row(f"attention, {part[0]}", case, float(part[6]), number(part[8]))


def far_attention(text):
    for line in text.splitlines():
        part = cells(line)
        if line.startswith("| ") and len(part) == 9 and re.fullmatch(r"[\d.]+", part[4]):
            yield row("attention, K and V in VRAM", f"{part[0]}, {part[1]} cells", float(part[4]))
            yield row("attention, K and V in RAM", f"{part[0]}, {part[1]} cells", float(part[5]))


def sliding(text):
    for mode, us in re.findall(r"^\s+(sliding|sparse|sparse alone): .*?([\d.]+) us a layer", text, re.M):
        yield row("attention, sliding window", mode, float(us))


def layers(text):
    labels = []
    for line in text.splitlines():
        if line.startswith("kernel (us per launch"):
            labels = [line[34:][i : i + 20].strip() for i in range(0, len(line) - 34, 20)]
        elif labels and line.strip() and not line.startswith(("=", "delta window")):
            for label, cell in zip(labels, (line[34:][i : i + 20].split() for i in range(0, len(line) - 34, 20))):
                if len(cell) == 2 and re.fullmatch(r"[\d.]+", cell[0]):
                    yield row(f"layer, {line[:34].strip()}", label, float(cell[0]), float(cell[1]) or None)
        elif not line.strip():
            labels = []


def mixer(text):
    shape = ty = ""
    for line in text.splitlines():
        card = re.match(r"CUDA\d+ .*?, (\d+) streams of (\d+), rank (\d+)", line)
        head = re.match(r"(\S+) \((?:[\d.]+ MB a matrix|a prompt)", line)
        rows = re.match(r"\s+(\d+) rows: (.*)", line)
        if card:
            shape = f"{card[1]}x{card[2]}x{card[3]}"
        elif head:
            ty = head[1]
        elif rows:
            for name, us, gbs in re.findall(r"(down|up|both|one launch|tensor cores)\s+([\d.]+) us\s+([\d.]+) GB/s", rows[2]):
                if name != "one launch" or "(the two launches)" not in rows[2]:
                    yield row(f"mixer read, {name}", f"{ty} {shape}, {rows[1]} rows", float(us), float(gbs))
            whole = re.search(r"([\d.]+) us a read", rows[2])
            if whole:
                yield row("mixer read of a prompt", f"{ty} {shape}, {rows[1]} rows", float(whole[1]))


def selection(text):
    for cell, rows, scores, select, both in re.findall(r"(\d+) cells, (\d+) rows: scores\s+([\d.]+) us \| select\s+([\d.]+) us \| both\s+([\d.]+) us", text):
        for name, us in (("scores", scores), ("selection", select), ("both", both)):
            yield row(f"indexer, {name}", f"{cell} cells, {rows} rows", float(us))


def two(text):
    for shape, rows, apart, one in re.findall(r"^\s+(\S+:.*?) (\d+) rows: separate\s+([\d.]+) us, one launch\s+([\d.]+) us", text, re.M):
        yield row("two products, separate", f"{shape}, {rows} rows", float(apart))
        yield row("two products, one launch", f"{shape}, {rows} rows", float(one))


def experts(text):
    for line in text.splitlines():
        part = cells(line)
        if not line.startswith("| ") or len(part) != 11 or not re.fullmatch(r"[\d.]+", part[4]):
            continue
        case = f"{part[0]} as {part[1].split(' (')[0]}"
        yield row("experts, decode", f"{case}, 1 row", float(part[4]), float(part[6]))
        yield row("experts, decode", f"{case}, 8 rows", float(part[5]))
        for rows, us in ((8, part[7]), (64, part[8])):
            yield row("experts, many rows", f"{case}, {rows} rows", float(us))
        yield row("experts, many rows", f"{case}, 512 rows", float(part[9]), tops=float(part[10]), peak="f16_f32")


def sampler(text):
    for name, rows, us in re.findall(r"^(\S.*?), (\d+) rows: wall [\d.]+ us, device ([\d.]+) us", text, re.M):
        yield row("sampler", f"{name}, {rows} rows", float(us))


def upload(text):
    for size, streams, gbs, us in re.findall(r"^\s*(\d+) K\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M):
        yield row("upload from RAM", f"copies of {size} KiB, {streams} streams", float(us), float(gbs), peak="link")


READERS = {
    "few-rows": few_rows, "few-rows-small": few_rows, "prefill": prefill, "attention": attention, "attention-flash-next": attention,
    "attention-from-ram": far_attention, "attention-sliding": sliding, "layers": layers, "mixer-flash-next": mixer, "mixer-35b": mixer,
    "mixer-35b-f32-inject": mixer, "mixer-prompt": mixer, "selection": selection, "selection-dense": selection, "two-products": two,
    "experts": experts, "sampler": sampler, "upload": upload,
}


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def peaks(out):
    """What bench `peak` measured, or None."""
    try:
        return json.loads((out / "benches/peak.txt").read_text().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None


def share(one, peak):
    """The row's part of what the card can do, in percent."""
    if not peak or one["peak"] == "link" or one["kernel"].startswith("attention, prompt"):  # Its products bound it, not the reading.
        return None
    if one["tops"] and one["peak"]:
        return 100 * one["tops"] / peak[one["peak"]]
    return 100 * one["gbs"] / peak["read_gbs"] if one["gbs"] else None


def markdown(titles, rows):
    lines = ["| " + " | ".join(titles) + " |", "| --- |" + " --- |" * (len(titles) - 1)]
    return lines + ["| " + " | ".join(str(cell).replace("|", "/") for cell in one) + " |" for one in rows]


# What the cases of a bench are of, where two benches time the same kernels.
SHAPE = {"attention": "27B", "attention-flash-next": "Flash-Next", "mixer-35b-f32-inject": "inject in f32", "selection": "35B", "selection-dense": "16 heads of 256"}
FULL_ONLY = {"mixer-35b-f32-inject", "selection-dense"}


def bench_rows(out):
    for name, reader in READERS.items():
        path = out / "benches" / f"{name}.txt"
        if path.is_file():
            for one in reader(path.read_text(errors="replace")):
                yield one | {"bench": name, "case": one["case"] + (f" ({SHAPE[name]})" if name in SHAPE else "")}


# What the short table keeps of each kind of kernel, by its case; the full one is in kernels.md.
KEPT = [
    ("weights, tensor cores", r", (512|1024) rows$"),
    ("weights", r", [18] rows$"),
    ("attention, (decode|window)", r"^q8/q8, (1|8) rows, 1 sequences, 32768 cells"),
    ("attention, prompt", r"^q8/q8, 1024 rows, "),
    ("attention, K and V", r", 131072 cells"),
    ("layer", r"^(1 seq x 1 row|512 rows)$"),
    ("mixer read", r"^(q8_0|bf16|q4_K) \S+ (1|8|512) rows$"),
    ("indexer", r"^(131072|393216) cells, 1 rows"),
    ("two products", r", 1 rows$"),
    ("experts, decode", r"gate and up, 1 row$"),
    ("experts, many rows", r"gate and up, 512 rows$"),
    ("sampler", r", 1 rows$"),
    ("upload", r"^copies of (900|3072|65536) KiB, 1 streams"),
]


def short(rows):
    """The rows a reader looks at first: one layout of a matrix, the fastest path of a prompt's product, a few cases."""
    kept = [one for one in rows if one.get("bench") not in FULL_ONLY and next((bool(re.search(case, one["case"])) for kernel, case in KEPT if re.match(kernel, one["kernel"])), True)]
    in_layout = {one["case"] for one in kept if one["kernel"] == "weights, device's layout"}
    fastest = {}
    for one in kept:
        if one["kernel"].startswith("weights, tensor cores"):
            fastest[one["case"]] = max(fastest.get(one["case"], one), one, key=lambda r: r["tops"])
    wide = {case.split(",")[0] for case in fastest if case.endswith(", 1024 rows")}
    for one in kept:
        if one["kernel"].startswith("weights, tensor cores"):
            if fastest[one["case"]] is one and (one["case"].endswith(", 1024 rows") or one["case"].split(",")[0] not in wide):
                yield one
        elif not (one["kernel"] == "weights, file's layout" and one["case"] in in_layout):
            yield one


def bench_table(out, choose=short):
    peak = peaks(out)
    lines = []
    if peak:
        lines += [f"The card at most (loops of the instruction alone): int8 products {peak['int8']:.0f} TOPS, f16 products with f32 sums {peak['f16_f32']:.0f}, "
                  f"with f16 sums {peak['f16_f16']:.0f}, f32 {peak['f32']:.1f} TFLOPS; reading VRAM {peak['read_gbs']:.0f} GB/s.",
                  "The share is of the product a kernel runs, or of the reading speed (\"cache\": more than the VRAM gives, so the L2 cache serves much of it).", ""]
    failed = [(p.stem, r["said"]) for p in sorted((out / "benches").glob("*.json")) if (r := load(p)) and r.get("code")]
    lines += [f"- the bench `{name}` FAILED ({said}): see its output" for name, said in failed] + ([""] if failed else [])
    rows = []
    for one in choose(list(bench_rows(out))):
        part = share(one, peak)
        speed = f"{one['tops']:.1f} TOPS" if one["tops"] else f"{one['gbs']:.0f} GB/s" if one["gbs"] else ""
        rows.append([one["kernel"], one["case"], f"{one['us']:.1f}", speed, "" if not part else "cache" if part > 100 else f"{part:.0f} %", one["note"]])
    return lines + markdown(["Kernel", "Case", "us", "Speed", "Share of the peak", ""], rows)


def clocks_table(out):
    """Whether the card held its clocks: the median and the lowest while a bench ran."""
    def of(seen, field):
        """The field's numbers: nvidia-smi says [N/A] for what a card does not tell, and some versions give fractions."""
        return [float(one[field]) for one in seen if re.fullmatch(r"[\d.]+", one.get(field) or "")]

    rows = []
    for path in sorted((out / "benches").glob("*.clocks.csv")):
        with open(path) as file:
            seen = [one for one in csv.DictReader(file) if (of([one], "utilization.gpu") or [0])[0] > 50]
        clocks, heat = of(seen, "clocks.sm"), of(seen, "temperature.gpu")
        if clocks:
            rows.append([path.name.removesuffix(".clocks.csv"), f"{statistics.median(clocks):.0f}", f"{min(clocks):.0f}", f"{max(heat):.0f}" if heat else "",
                         f"{seen[-1]['pcie.link.gen.current']}.0 x{seen[-1]['pcie.link.width.current']}"])
    return markdown(["Bench", "Clock, median MHz", "lowest", "Temperature at most", "PCIe"], rows) if rows else []


def test_counts(text):
    """How many tests of a suite passed, and the names of those that failed."""
    found = re.search(r"^test result: \S+ (\d+) passed; (\d+) failed", text, re.M)
    failed = sorted({name for name in re.findall(r"^test (\S+) .*?FAILED$", text, re.M)} | {name for name in re.findall(r"^    (\S+)$", text.rpartition("\nfailures:\n")[2], re.M) if found and int(found[2])})
    begun = re.findall(r"^test (\S+) \.\.\.", text, re.M)
    if not found and begun:  # It ended in the middle of a test.
        failed = sorted(set(failed) | {begun[-1]})
    skipped = len(re.findall(r"^skipped", text, re.M))
    return {"passed": int(found[1]) if found else max(0, len(begun) - len(failed)), "failed": failed, "skipped_lines": skipped}


def correctness(out, to=None):
    rows = []
    for path in sorted((out / "correct").glob("*.json"), key=lambda p: p.stat().st_mtime):
        record = load(path)
        if not record or "key" not in record:
            continue
        failed = [f"{name} ({record.get('alone', {}).get(name, 'not run alone')})" for name in record.get("failed", [])]
        rows.append([path.stem, "ok" if record["code"] == 0 else f"FAILED ({record['said']})", record.get("passed", ""), "; ".join(failed), f"{record['seconds']:.0f} s"])
    lines = markdown(["Suite", "Result", "Passed", "Failed", "Time"], rows) if rows else []
    if to and lines:
        print("\n".join(["", *lines, ""]), file=to, flush=True)
    return lines


def kernels(path):
    """The rows of nsys's cuda_gpu_kern_sum, the longest first."""
    try:
        with open(path) as file:
            lines = [line for line in file if "," in line]
    except OSError:
        return []
    return list(csv.DictReader(lines))


def drafted(record):
    """Says so where an engine drafted although no drafts were asked."""
    drafts = sum((record[part].get("timings") or {}).get("draft_n") or 0 for part in ("prompt", "decode"))
    return f" (it DRAFTED {drafts} tokens all the same)" if drafts and not record.get("drafts_asked", True) else ""


def rates(record):
    prompt, decode, more = record.get("prompt"), record.get("decode"), " (--short)" if record.get("short") else ""
    return f"prompt {prompt['prompt_rate']:.0f} tokens/s of {prompt['prompt_tokens']}, decode {decode['decode_rate']:.1f} tokens/s of {decode['written']}{more}{drafted(record)}" if prompt and decode else record["said"]


def model_part(out):
    lines = []
    for name in ("profile", "nsys", "ncu", "weight-pass", "expert-layer"):
        record = load(out / "model" / f"{name}.json")
        if record:
            lines.append(f"- {name}{' of ' + record['model'] if 'model' in record else ''}: {rates(record) if 'prompt' in record else record['said']}")
    for part in ("prompt", "decode"):
        rows = [[one["Name"].split("(")[0], one["Instances"], f"{float(one['Total Time (ns)']) / 1e6:.1f}", f"{float(one['Avg (ns)']) / 1e3:.1f}", one["Time (%)"]]
                for one in kernels(out / "model" / f"kernels-{part}.csv")[:20]]
        if rows:
            lines += ["", f"The kernels of the {part} (nsys):", "", *markdown(["Kernel", "Launches", "Together, ms", "Each, us", "Share, %"], rows)]
    profile = out / "model/profile.log"
    if profile.is_file():
        found = re.findall(r"step profile of .*", profile.read_text(errors="replace"))
        if found:
            lines += ["", "The last lines of the step profile:", "", "```", *found[-3:], "```"]
    return lines


def strata_part(out):
    records = [(path.stem, load(path)) for path in sorted((out / "strata").glob("?-*.json"))]
    records = [(name, record) for name, record in records if record]
    if not records:
        return []
    lines = markdown(["Run", "Speed"], [[name, rates(record)] for name, record in records])
    for part, rate in (("prompt", "prompt_rate"), ("decode", "decode_rate")):
        means = {engine: statistics.mean(values) for engine in ("ares", "strata") if (values := [r[part][rate] for _, r in records if r["engine"] == engine and part in r])}
        if len(means) == 2 and means["strata"]:
            lines += ["", f"{part}: Ares at {100 * means['ares'] / means['strata']:.0f} % of Strata's speed ({means['ares']:.1f} and {means['strata']:.1f} tokens/s)"]
    return lines


def whole(out):
    """The page that goes into the archive."""
    lines = ["# Ares on Turing: the kernels on one card", ""]
    facts = load(out / "facts/machine.json")
    if facts:
        card = facts["card"]
        lines += [f"- {card['name']}, class {card['compute_cap']}, {card['memory.total']} MiB, driver {card['driver_version']}, PCIe {card['pcie.link.gen.max']}.0 x{card['pcie.link.width.current']}",
                  f"- {facts['cpu']}, {facts['threads']} threads, {facts['ram_mib'].get('MemTotal', 0) / 1024:.0f} GiB of RAM; {facts['system']}, Linux {facts['kernel']}",
                  f"- commit {facts['commit'][:12]}{' with changes of its own' if facts['changed_files'] else ''}; {facts['tools']['nvcc']}",
                  *(["- A TEST BUILD: the Turing paths on a newer card. Its times say nothing about Turing."] if facts["turing_paths_test_build"] else [])]
    for title, part in (("Correct?", correctness(out)), ("The model", model_part(out)), ("Against Strata", strata_part(out)), ("The kernels (all cases: kernels.md)", bench_table(out)),
                        ("The clocks while the benches ran", clocks_table(out))):
        if part:
            lines += ["", f"## {title}", "", *part]
    return "\n".join(lines) + "\n"
