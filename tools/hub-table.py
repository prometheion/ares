#!/usr/bin/env python3
"""Makes the source table of ares-hub again: crates/hub/src/table/sources.rs and crates/hub/data/.

Run by hand at a release, after the revisions below were set to the ones Ares is to name. It asks
Hugging Face's API for the files of every repository at its revision (path, bytes, sha256 of the LFS
object), reads the header of every model file and the norms of one quant with range requests, and
writes what it got: no value of the table is typed by hand.

    python3 tools/hub-table.py [--headers DIR] [--check]

--headers keeps the headers read in DIR (JSON, a file each) and takes those that are there.
--check writes nothing and fails where the files in the tree differ from what it would write.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import urllib.request

BASE = "https://huggingface.co"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "hub")

MODELS = [
    {
        "name": "qwen3.8-27b",
        "title": "Qwen3.8 27B",
        "repository": "unsloth/Qwen3.8-27B-GGUF",
        "revision": "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        "prefix": "Qwen3.8-27B-",
        "licence": ("Apache-2.0", "https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE"),
        "mtp": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
        # Whether a load by name drafts with the block when --drafters is not given.
        "mtp_by_default": True,
        "dflash": (
            "incoai/Qwen3.8-27B-DFlash2-GGUF",
            "144eb06583b4fb0b6e54bc814b16a206a240f4d2",
            "Qwen3.8-27B-DFlash2-Q8_0.gguf",
        ),
        # The tensors of the family's fingerprint, read from every quant, and the quant whose
        # older MTP blocks are read.
        "family": ["output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ssm_a"],
        "family_quant": "UD-Q4_K_S",
    },
    {
        "name": "qwen3.8-flash-next",
        "title": "Qwen3.8 Flash-Next",
        "repository": "unsloth/Qwen3.8-Flash-Next-GGUF",
        "revision": "f5d175de2cf7f720d45d6064019a81fcf056e986",
        "prefix": "Qwen3.8-Flash-Next-",
        "licence": ("Qwen Community 1.0", "https://huggingface.co/Qwen/Qwen3.8-Flash-Next"),
        "mtp": "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        "mtp_by_default": True,
        "dflash": (
            "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF",
            "4f5a39be8f0a9e9a573ac9824251830a8f4096d9",
            "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
        ),
        "family": ["output_hc_norm.weight", "blk.0.hc_attn_norm.weight", "blk.0.ssm_a"],
        "family_quant": "UD-IQ2_XS",
    },
    {
        "name": "qwen4-35b-a3b",
        "title": "Qwen4 35B-A3B",
        "repository": "unsloth/Qwen4-35B-A3B-GGUF",
        # Unsloth published the quants again on 2026-12-07 with a new MTP block (blk.40.*).
        "revision": "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
        "prefix": "Qwen4-35B-A3B-",
        "licence": ("Apache-2.0", "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE"),
        # Every quant carries the block too; this is the block alone, in Q8_0.
        "mtp": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        # Older revisions whose quants a load takes as well: a file of the same path and size there
        # is accepted by its sha256 too (`older` of its File), so that a download made before stays
        # good. Their quants carry an older block.
        "older_revisions": ["85a51187d937d87d799be9a10fa30732ee31432c"],
        # The norm by which the older block is told, read from the family's quant at each older
        # revision: a load that drafts with it says so, and a load by name drafts with no block
        # by default then.
        "older_mtp": "blk.40.nextn.enorm.weight",
        # The first load with a setup measures whether the block pays there and leaves it out where
        # it does not (docs/dev/experiments/qwen4-35b.md, 2026-12-09).
        "mtp_by_default": True,
        # No DFlash drafter of the model's makers or of incoai's on Hugging Face yet.
        "dflash": None,
        "family": ["output_hc_norm.weight", "blk.0.hc_attn_norm.weight", "blk.0.ssm_a"],
        "family_quant": "UD-Q4_K_XL",
        # The n-gram table: the one tensor of the last file of a quant that has it, and the files
        # of another precision of it that the repository keeps in a folder of their own
        # (`engram/*.gguf_file`, which no tool that scans for models picks up).
        "table": "per_layer_token_embd.weight",
        "tables": "engram/",
        # Every quant has every tensor, the block too; BF16 stores the shared experts' gates as
        # [2048, 1] where the others and the loader have [2048].
        "shape_quant": "UD-Q8_K_XL",
    },
    {
        "name": "muse-glimmer",
        "title": "Muse Glimmer 1.5 30B",
        "repository": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "revision": "1491ead86f7115fd71108463163dbe4382e749d1",
        "prefix": "Muse-Glimmer-1.5-30B-",
        "licence": ("Apache-2.0", "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE"),
        # Muse Glimmer has no MTP block.
        "mtp": None,
        "mtp_by_default": False,
        "dflash": (
            "unsloth/Muse-Glimmer-1.5-30B-GGUF",
            "1491ead86f7115fd71108463163dbe4382e749d1",
            "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        ),
        "family": ["output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"],
        "family_quant": "UD-Q4_K_XL",
    },
    {
        "name": "mistral-5-nano",
        "title": "Mistral 5 Nano",
        "repository": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "revision": "230bd63684ec5070de38c6feecec8ce2767de429",
        "prefix": "NemoChonk-Nano-95B-A7B-Preview-",
        "licence": (
            "Mistral 5 Ecosystem Open-Weight License",
            "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md",
        ),
        # No quant carries the block. The first load with a setup measures whether it pays there.
        "mtp": "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "mtp_by_default": True,
        "dflash": None,
        # The image projector in the model's repository.
        "mmproj": "mmproj-BF16.gguf",
        "family": ["output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ssm_a.weight"],
        "family_quant": "UD-Q4_K_XL",
        # No quant in BF16.
        "shape_quant": "UD-Q8_K_XL",
    },
]

# ggml's types by number, as ares-core names them, and their blocks (values, bytes).
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
}
NUMBERS = {name: number for number, (name, _, _) in TYPES.items()}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
           11: "<q", 12: "<d"}


def get(url, first=None, last=None):
    headers = {"User-Agent": "ares"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as answer:
        return answer.read()


class Short(Exception):
    """The bytes read end inside the header."""


class Cursor:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, n):
        if self.at + n > len(self.data):
            raise Short()
        self.at += n
        return self.data[self.at - n:self.at]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def text(self):
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind == 9:
            of, n = self.u32(), self.u64()
            if of == 8:
                for _ in range(n):
                    self.take(self.u64())
                return {"array_of": "str", "len": n}
            size = struct.calcsize(SCALARS[of])
            raw = self.take(size * n)
            if n > 256:
                return {"array_of": of, "len": n}
            return [struct.unpack_from(SCALARS[of], raw, i * size)[0] for i in range(n)]
        return struct.unpack(SCALARS[kind], self.take(struct.calcsize(SCALARS[kind])))[0]


def parse(data):
    c = Cursor(data)
    if c.take(4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    version, n_tensors, n_meta = c.u32(), c.u64(), c.u64()
    meta, tensors = {}, []
    for _ in range(n_meta):
        key = c.text()
        meta[key] = c.value(c.u32())
    for _ in range(n_tensors):
        name = c.text()
        dims = [c.u64() for _ in range(c.u32())]
        kind, offset = c.u32(), c.u64()
        tensors.append([name, dims, TYPES[kind][0], offset])
    return {"version": version, "meta": meta, "tensors": tensors, "header_bytes": c.at}


def header(url, path, keep):
    kept = os.path.join(keep, os.path.basename(path) + ".json") if keep else None
    if kept and os.path.exists(kept):
        with open(kept) as file:
            return json.load(file)
    # Only the first part of a split file holds the metadata with the tokenizer.
    n = 256 << 10 if re.search(r"-0000[2-9]-of-|\.gguf_file$", path) else 12 << 20
    while True:
        try:
            found = parse(get(url, 0, n - 1))
            break
        except Short:
            n *= 2
            if n > 1 << 28:
                raise
    if kept:
        with open(kept, "w") as file:
            json.dump(found, file)
    return found


def trimmed(dims):
    """The dimensions without trailing ones: [2048, 1] is [2048] (Qwen4-35B-A3B's BF16 file stores
    the shared expert's gate so, its quants as a vector)."""
    if dims is None:
        return None
    dims = list(dims)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return dims


def tensor_bytes(dims, kind):
    _, values, size = TYPES[NUMBERS[kind]]
    n = 1
    for dim in dims:
        n *= dim
    return n // values * size


def files(repository, revision, ending=".gguf"):
    found = json.loads(get(f"{BASE}/api/models/{repository}/revision/{revision}?blobs=true"))
    if found["sha"] != revision:
        raise SystemExit(f"{repository}: asked for {revision}, answered {found['sha']}")
    return {
        s["rfilename"]: (s["size"], s["lfs"]["sha256"])
        for s in found["siblings"]
        if s.get("lfs") and s["rfilename"].endswith(ending)
    }


def meta_line(key, value):
    if isinstance(value, bool):
        return f"= {key} bool {str(value).lower()}"
    if isinstance(value, int):
        return f"= {key} uint {value}"
    if isinstance(value, float):
        # The float32 the file holds, so that its bits come back.
        return f"= {key} float 0x{struct.unpack('<I', struct.pack('<f', value))[0]:08x}"
    if isinstance(value, str):
        return f"= {key} str {value}"
    if isinstance(value, list) and value and all(isinstance(v, bool) for v in value):
        # Qwen4-35B-A3B's files say which layers are recurrent (`attention.recurrent_layers`).
        return f"= {key} bools {','.join(str(v).lower() for v in value)}"
    if isinstance(value, list) and all(isinstance(v, int) for v in value):
        return f"= {key} uints {','.join(str(v) for v in value)}"
    raise SystemExit(f"a metadata key of a kind the shape has no line for: {key} = {value!r}")


def runs(kinds):
    out = []
    for kind in kinds:
        if out and out[-1][0] == kind:
            out[-1][1] += 1
        else:
            out.append([kind, 1])
    return ",".join(kind if n == 1 else f"{kind}*{n}" for kind, n in out)


def rust_file(indent, path, size, sha, older=()):
    pad = " " * indent
    shas = "".join(f"\n{pad}        \"{o}\"," for o in older)
    shas = f"[{shas}\n{pad}    ]" if shas else "[]"
    return (f"{pad}File {{\n{pad}    path: \"{path}\",\n{pad}    bytes: {size},\n"
            f"{pad}    sha256: \"{sha}\",\n{pad}    older: &{shas},\n{pad}}}")


def norm(url, found, name):
    """The sha256 of the F32 tensor `name` of the file at `url` whose header is `found`; None where it
    has no such tensor."""
    for tensor, dims, kind, offset in found["tensors"]:
        if tensor == name:
            if kind != "F32":
                raise SystemExit(f"{url}: {name} is {kind}")
            align = found["meta"].get("general.alignment", 32)
            start = (found["header_bytes"] + align - 1) // align * align + offset
            return hashlib.sha256(get(url, start, start + tensor_bytes(dims, kind) - 1)).hexdigest()
    return None


def model(entry, keep, written):
    repository, revision = entry["repository"], entry["revision"]
    listed = files(repository, revision)
    quants = {}
    for path in sorted(listed):
        base = os.path.basename(path)
        match = re.fullmatch(re.escape(entry["prefix"]) + r"(.+?)(-\d{5}-of-\d{5})?\.gguf", base)
        if match and not path.startswith("MTP/"):
            quants.setdefault(match.group(1), []).append(path)
    order = sorted(quants, key=lambda q: sum(listed[p][0] for p in quants[q]))

    url = lambda path: f"{BASE}/{repository}/resolve/{revision}/{path}"
    # The shape is the full model's: BF16, whose file has every tensor, unless the entry names a
    # quant that has every tensor too and the dimensions the others have.
    whole = [header(url(path), path, keep) for path in quants[entry.get("shape_quant", "BF16")]]
    shape = [(name, dims) for part in whole for name, dims, _, _ in part["tensors"]]
    dims_of = dict(shape)
    architecture = whole[0]["meta"]["general.architecture"]
    lines = [f"# {entry['name']}: what every quant of {repository} holds, by tools/hub-table.py"]
    for key, value in sorted(whole[0]["meta"].items()):
        if key in ("general.architecture", "general.name") or key.startswith(architecture + "."):
            lines.append(meta_line(key, value))
    lines += [f"{name} {'x'.join(str(d) for d in dims)}" for name, dims in shape]
    written[f"data/{entry['name']}.shape"] = "\n".join(lines) + "\n"

    lines = [f"# {entry['name']}: the tensors' types of every quant, by tools/hub-table.py"]
    parts_of = {}
    for quant in order:
        kinds, parts_of[quant] = {}, []
        # From the last part on: the first one of a split file holds the metadata, and where the
        # others have every tensor it is not read.
        for path in reversed(quants[quant]):
            if len(kinds) == len(shape):
                break
            found = header(url(path), path, keep)
            parts_of[quant].append((path, found))
            for name, dims, kind, _ in found["tensors"]:
                # What an NVFP4 file holds beside its matrices: a few bytes no plan counts.
                if name.endswith((".scale", ".input_scale")):
                    continue
                if trimmed(dims_of.get(name)) != trimmed(dims):
                    raise SystemExit(f"{path}: {name} is {dims}, not {dims_of.get(name)}")
                kinds[name] = kind
        lines.append(f"{quant} {runs(kinds.get(name, '-') for name, _ in shape)}")
    written[f"data/{entry['name']}.types"] = "\n".join(lines) + "\n"

    # The norms of every quant: one set where all are made of the same weights, more where the
    # repository has quants of another version of them (Muse Glimmer's UD-Q4_K_XL).
    family = []
    for quant in order:
        found_norms = []
        for name in entry["family"]:
            for path, found in parts_of[quant]:
                sha = norm(url(path), found, name)
                if sha is not None:
                    found_norms.append((name, sha))
        if len(found_norms) != len(entry["family"]):
            raise SystemExit(f"{entry['name']}: not every tensor of the family was found in {quant}")
        if found_norms not in family:
            family.append(found_norms)

    has_mtp = entry.get("mtp") is not None
    if not has_mtp and entry["mtp_by_default"]:
        raise SystemExit(f"{entry['name']}: mtp_by_default without an MTP block")
    mtp_revision = entry.get("mtp_revision", revision)
    mtp_listed = (listed if mtp_revision == revision else files(repository, mtp_revision)) if has_mtp else {}
    # The files of the older revisions that are taken too: the same path and size, another sha256.
    older_files = {}
    for old in entry.get("older_revisions", []):
        if old == revision:
            raise SystemExit(f"{entry['name']}: {old} is its revision and an older one")
        for path, (size, sha) in files(repository, old).items():
            if path in listed and listed[path][0] == size and sha != listed[path][1]:
                older_files.setdefault(path, []).append(sha)
    # The older blocks' norms, from the family's quant at each older revision; none of them may be
    # the norm of the block the table names, and where the block drafts by default the quants of
    # the revision must carry the block the table names.
    older = []
    if entry.get("older_mtp"):
        if not has_mtp:
            raise SystemExit(f"{entry['name']}: older_mtp without an MTP block")
        name = entry["older_mtp"]
        first = quants[entry["family_quant"]][0]
        at = lambda rev, path: f"{BASE}/{repository}/resolve/{rev}/{path}"
        current = norm(at(mtp_revision, entry["mtp"]),
                       header(at(mtp_revision, entry["mtp"]), entry["mtp"], None), name)
        carried = norm(at(revision, first), header(at(revision, first), first, None), name)
        if entry["mtp_by_default"] and carried != current:
            raise SystemExit(f"{entry['name']}: its quants at {revision} carry another block than "
                             f"{entry['mtp']}, which would draft by default")
        for old in entry["older_revisions"]:
            sha = norm(at(old, first), header(at(old, first), first, None), name)
            if sha is None or current is None or sha == current:
                raise SystemExit(f"{entry['name']}: {name} at {old} is no older block ({sha})")
            older.append((name, sha))

    licence, link = entry["licence"]
    out = ["    Named {"]
    out.append(f"        name: \"{entry['name']}\",")
    out.append(f"        title: \"{entry['title']}\",")
    out.append(f"        architecture: \"{architecture}\",")
    out.append(f"        licence: Licence {{\n            name: \"{licence}\",\n"
               f"            link: \"{link}\",\n        }},")
    out.append(f"        source: Source {{\n            repository: \"{repository}\",\n"
               f"            revision: \"{revision}\",\n        }},")
    out.append("        quants: &[")
    table = entry.get("table")
    for quant in order:
        # Whether the last file of the quant holds the n-gram table and nothing else.
        own = False
        if table and len(quants[quant]) > 1:
            last = [found for path, found in parts_of[quant] if path == quants[quant][-1]]
            own = bool(last) and [t[0] for t in last[0]["tensors"]] == [table]
        out.append(f"            Quant {{\n                name: \"{quant}\",\n"
                   "                files: &[")
        for path in quants[quant]:
            out.append(rust_file(20, path, *listed[path], older_files.get(path, ())) + ",")
        out.append(f"                ],\n                table: {str(own).lower()},\n            }},")
    out.append("        ],")
    tables = []
    if entry.get("tables"):
        found_tables = files(repository, revision, ".gguf_file")
        for path in sorted(found_tables):
            if not path.startswith(entry["tables"]):
                continue
            tensors = header(url(path), path, keep)["tensors"]
            if [t[0] for t in tensors] != [table]:
                raise SystemExit(f"{path}: not a file of the table {table} alone")
            tables.append((tensors[0][2], path, found_tables[path]))
        # From the most precise to the least, as the sizes say.
        tables.sort(key=lambda t: -t[2][0])
    if tables:
        out.append("        tables: &[")
        for kind, path, (size, sha) in tables:
            out.append(f"            Table {{\n                ty: GgmlType::{kind},\n"
                       f"                file: {rust_file(16, path, size, sha).lstrip()},\n"
                       "            },")
        out.append("        ],")
    else:
        out.append("        tables: &[],")
    if has_mtp:
        out.append("        mtp: Some(Single {")
        out.append(f"            source: Source {{\n                repository: \"{repository}\",\n"
                   f"                revision: \"{mtp_revision}\",\n            }},")
        out.append("            file: " + rust_file(12, entry["mtp"], *mtp_listed[entry["mtp"]]).lstrip()
                   + ",\n            target_layers: &[],\n        }),")
    else:
        out.append("        mtp: None,")
    out.append(f"        mtp_by_default: {str(entry['mtp_by_default']).lower()},")
    if entry["dflash"] is None:
        out.append("        dflash: None,")
    else:
        dflash_repository, dflash_revision, dflash = entry["dflash"]
        dflash_files = files(dflash_repository, dflash_revision)
        dflash_url = f"{BASE}/{dflash_repository}/resolve/{dflash_revision}/{dflash}"
        dflash_layers = header(dflash_url, dflash, keep)["meta"].get("dflash.target_layers")
        if not isinstance(dflash_layers, list) or not all(isinstance(l, int) for l in dflash_layers):
            raise SystemExit(f"{dflash}: no dflash.target_layers list")
        out.append("        dflash: Some(Single {")
        out.append(f"            source: Source {{\n                repository: "
                   f"\"{dflash_repository}\",\n                revision: \"{dflash_revision}\","
                   f"\n            }},")
        out.append("            file: " + rust_file(12, dflash, *dflash_files[dflash]).lstrip()
                   + ",\n            target_layers: &[" + ", ".join(str(l) for l in dflash_layers)
                   + "],\n        }),")
    if entry.get("mmproj") is None:
        out.append("        mmproj: None,")
    else:
        mmproj = entry["mmproj"]
        if mmproj not in listed:
            raise SystemExit(f"{entry['name']}: {mmproj} is not at {revision}")
        out.append("        mmproj: Some(Single {")
        out.append(f"            source: Source {{\n                repository: \"{repository}\",\n"
                   f"                revision: \"{revision}\",\n            }},")
        out.append("            file: " + rust_file(12, mmproj, *listed[mmproj]).lstrip()
                   + ",\n            target_layers: &[],\n        }),")
    def norm_lines(norms, pad):
        for name, sha in norms:
            out.append(f"{pad}Norm {{\n{pad}    tensor: \"{name}\",\n{pad}    sha256: \"{sha}\",\n{pad}}},")

    out.append("        family: &[")
    for norms in family:
        out.append("            &[")
        norm_lines(norms, " " * 16)
        out.append("            ],")
    out.append("        ],")
    if older:
        out.append("        older_mtp: &[")
        norm_lines(older, " " * 12)
        out.append("        ],")
    else:
        out.append("        older_mtp: &[],")
    out.append(f"        shape: include_str!(\"../../data/{entry['name']}.shape\"),")
    out.append(f"        types: include_str!(\"../../data/{entry['name']}.types\"),")
    out.append("    },")
    print(f"{entry['name']}: {len(order)} quants, {len(shape)} tensors")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headers")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    written = {}
    entries = [model(entry, args.headers, written) for entry in MODELS]
    written["src/table/sources.rs"] = (
        "//! Written by tools/hub-table.py from what Hugging Face answered: do not edit. Every path, "
        "size\n//! and sha256 is the API's at the revision named beside it.\n\n"
        "use ares_core::GgmlType;\n\n"
        "use super::{File, Licence, Named, Norm, Quant, Single, Source, Table};\n\n"
        "#[rustfmt::skip]\npub(super) static MODELS: &[Named] = &[\n" + "\n".join(entries) + "\n];\n")
    differ = []
    for name, text in written.items():
        path = os.path.join(ROOT, name)
        if args.check:
            with open(path) as file:
                if file.read() != text:
                    differ.append(name)
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as file:
                file.write(text)
    if differ:
        sys.exit(f"not what Hugging Face answers: {', '.join(differ)}")


if __name__ == "__main__":
    main()
