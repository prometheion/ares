#!/usr/bin/env python3
"""Converts a DFlash2 drafter as SGLang loads it (safetensors and config.json) into the GGUF
file Ares reads (architecture `dflash`).

    python3 -I tools/dflash-gguf.py SOURCE_DIR TARGET.gguf OUT_DIR [--gguf-py DIR]
        [--types bf16,q8_0,q4_k_m] [--llama-quantize PATH] [--name NAME]

SOURCE_DIR holds the drafter: `config.json` (architecture `DFlash2DraftModel`) and
`model.safetensors`, as RadixArk publishes RadixArk/Qwen4-35B-A3B-Dflash2. TARGET.gguf is the
model the drafter drafts for, any quant of it (the first part of a split file is enough): the
drafter has no vocabulary of its own, so its tokens are copied from there, and its width and
vocabulary are checked against it. OUT_DIR gets `NAME-BF16.gguf`, `NAME-Q8_0.gguf` and, with
`q4_k_m` among the types, `NAME-Q4_K_M.gguf`; NAME is the base model of the drafter's README
with `-DFlash2`, or `--name`.

- BF16 keeps every matrix as the drafter has it; norms and the convolutions' fixed weights are
  F32, as Ares reads them.
- Q8_0 is written here, with gguf-py's encoder (ggml's `quantize_row_q8_0_ref`).
- Q4_K_M is made from the BF16 file by llama.cpp's `llama-quantize` (`--llama-quantize`), which
  knows the architecture `dflash`. Ares needs none of the smaller files: at the first load of a
  drafter it writes it in 4 and in 2 bits itself and keeps what drafts best
  (docs/user/models.md, "Drafters").

The tool needs Python 3 with numpy, and gguf-py: installed (`pip install gguf`) or a llama.cpp
checkout's `gguf-py` directory named by `--gguf-py`. It reads only local files and never the
network. What it refuses, by name: a drafter of another architecture, a variant the DFlash
drafter of Ares does not run (an embedding or head of its own, a mask embedding, Gemma norms, a
scale or soft cap of the logits, a selector soft cap after correction, a scale of the embedding,
attention sinks, attention biases, a scale of the values, MLA attention, interleaved rotary, a
projector), a tensor it does not know, and a drafter whose width or vocabulary is not the
target's.

What a tensor is and how SGLang computes with it: SGLang's `python/sglang/srt/models/dflash.py`
(`DFlash2DraftModel`). The names Ares reads are those llama.cpp's converter writes for
architecture `dflash` (`conversion/qwen.py`, `DFlashModel`); like it, the target layers are
written one higher than the config names them, since the config names the layer whose output is
read and Ares names the layer whose input it is. The file's `dflash.target_feature_tap` is
written from `dflash_config.feature_tap_mode` (`hc_mean` -> `layer_input`, `attn_mix` ->
`attn_input`); without it a Qwen4-35B-A3B target takes `attn_input`, as llama.cpp's converter
does, and every other target writes no key.
Inside the block the attention is causal when the config's `is_causal` says so, else
`dflash_config.causal`, or, as SGLang reads a drafter whose layers all use the sliding window,
when neither says.
"""

import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

# SGLang's name of a tensor -> Ares's. `N` is the layer.
GLOBAL_TENSORS = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
LAYER_TENSORS = {
    "input_layernorm.weight": "attn_norm.weight",
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}

TYPES = ("bf16", "q8_0", "q4_k_m")
TAP_MODES = {"hc_mean": "layer_input", "attn_mix": "attn_input"}


class Refused(Exception):
    pass


def feature_tap(dflash, target_is_35b=False):
    """The `dflash.target_feature_tap` value for `dflash_config`, or None for no key."""
    mode = dflash.get("feature_tap_mode")
    if mode is None:
        return "attn_input" if target_is_35b else None
    if mode not in TAP_MODES:
        raise Refused(f"DFlash: unknown feature_tap_mode {mode!r}")
    return TAP_MODES[mode]


def check_source(source):
    """Refuses a source file that llama.cpp's converter reads but this tool would ignore."""
    if (source / "mask_embedding.pt").is_file():
        raise Refused("a drafter with its own mask embedding (mask_embedding.pt)")


def target_is_35b(arch, context_length, expert_count):
    """Whether the target GGUF is Qwen4-35B-A3B: the mixture qwen4exp with a 1M context."""
    return (
        arch == "qwen4exp"
        and context_length == 1_048_576
        and expert_count is not None
        and expert_count > 0
    )


def load_gguf_py(directory):
    if directory is not None:
        sys.path.insert(0, str(Path(directory).resolve()))
    try:
        import gguf  # noqa: PLC0415
    except ImportError as e:
        raise Refused(
            "gguf-py is not found: install it (pip install gguf) or name a llama.cpp checkout's "
            f"gguf-py directory with --gguf-py ({e})"
        ) from None
    return gguf


def read_safetensors(path):
    """The tensors of a safetensors file: name -> (dtype, shape, offset in the file, bytes)."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    size = path.stat().st_size
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if 8 + length + end > size:
            raise Refused(f"{path}: {name} reaches past the end of the file (is it complete?)")
        tensors[name] = (info["dtype"], tuple(info["shape"]), 8 + length + start, end - start)
    return tensors


def drafter_shape(config):
    """The drafter's shape from its config.json; a variant Ares does not run is refused."""
    if config.get("architectures") != ["DFlash2DraftModel"]:
        raise Refused(f"architectures is {config.get('architectures')}, not DFlash2DraftModel")
    dflash = config.get("dflash_config") or {}

    def own(key):
        # As llama.cpp's converter reads these (`conversion/qwen.py`): `dflash_config` first, then
        # the top level.
        return dflash.get(key, config.get(key))

    logit_scale = own("output_multiplier")
    softcap = own("final_logit_softcapping")
    embedding_scale = own("input_embedding_scale")
    tap = feature_tap(dflash)
    softcap_mode = dflash.get("selector_softcap_mode", "before_correction")
    if softcap_mode not in ("before_correction", "after_correction"):
        raise Refused(f"DFlash: unknown selector_softcap_mode {softcap_mode!r}")
    refused = [
        (config.get("has_embed_tokens", False) or dflash.get("has_embed_tokens", False),
         "an embedding table of its own"),
        (config.get("use_gemma_norm", False), "Gemma norms (1 + weight)"),
        (config.get("hidden_act", "silu") != "silu", f"activation {config.get('hidden_act')}"),
        (config.get("attention_bias", False) or dflash.get("attention_bias", False),
         "biases in attention"),
        (softcap_mode == "after_correction",
         "a selector soft cap after correction (selector_softcap_mode after_correction)"),
        (config.get("attention_sink_bias", False) or dflash.get("attention_sink_bias", False),
         "attention sinks"),
        (dflash.get("attention_value_scale") is not None, "a scale of attention's values"),
        (dflash.get("attention_mode", "gqa") != "gqa", f"attention {dflash.get('attention_mode')}"),
        (dflash.get("projector_type") is not None, f"projector {dflash.get('projector_type')}"),
        (logit_scale is not None and float(logit_scale) != 1.0, "a scale of the logits"),
        (softcap is not None and float(softcap) > 0, "a soft cap of the logits"),
        (embedding_scale is not None and float(embedding_scale) != 1.0,
         "a scale of the embedding"),
        (not config.get("rope_is_neox_style", config.get("is_neox_style", True)),
         "interleaved rotary pairs"),
        (float(config.get("partial_rotary_factor", 1.0)) != 1.0, "a partial rotary embedding"),
        (config.get("tie_word_embeddings", False), "tied embeddings"),
    ]
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    refused.append((rope.get("rope_type", "default") != "default",
                    f"rotary scaling {rope.get('rope_type')}"))
    refused.append((rope.get("use_fope", False), "FoPE rotary"))
    for bad, what in refused:
        if bad:
            raise Refused(f"the DFlash drafter of Ares does not run {what}")
    n_layer = int(config["num_hidden_layers"])
    use_swa = bool(dflash.get("use_swa", False))
    if not use_swa:
        layer_types = config.get("layer_types") or ["full_attention"] * n_layer
        if len(layer_types) != n_layer:
            raise Refused(f"layer_types has {len(layer_types)} entries for {n_layer} layers")
        if any(t != "sliding_attention" for t in layer_types):
            raise Refused(f"layers without the sliding window ({layer_types})")
    window = dflash.get("swa_window_size") or config.get("sliding_window")
    if not window:
        raise Refused("layers without the sliding window (no sliding_window)")
    block = int(dflash.get("block_size", config.get("block_size", 0)))
    if config.get("block_size") is not None and int(config["block_size"]) != block:
        raise Refused(f"block_size {config['block_size']} beside dflash_config's {block}")
    for key in ("conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k",
                "mask_token_id", "target_layer_ids"):
        if dflash.get(key) is None:
            raise Refused(f"dflash_config has no {key} (not a DFlash2 drafter with a selector)")
    head_dim = int(config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"])
    causal = config.get("is_causal")
    if causal is None:
        causal = dflash.get("causal")
    return {
        "n_layer": n_layer,
        "n_embd": int(config["hidden_size"]),
        "n_ff": int(config["intermediate_size"]),
        "n_head": int(config["num_attention_heads"]),
        "n_head_kv": int(config.get("num_key_value_heads", config["num_attention_heads"])),
        "head_dim": head_dim,
        "eps": float(config.get("rms_norm_eps", 1e-6)),
        "rope_base": float(rope.get("rope_theta", config.get("rope_theta", 10000.0))),
        "context": int(config.get("max_position_embeddings", 32768)),
        # SGLang (`_get_dflash_attention_type`): `is_causal` when the config says it, else
        # `dflash_config.causal`, else a sliding layer is a decoder layer, causal.
        "causal": True if causal is None else bool(causal),
        "window": int(window),
        "block": block,
        "conv_kernel": int(dflash["conv_kernel_size"]),
        "conv_group": int(dflash["conv_group_size"]),
        "rank": int(dflash["selector_rank"]),
        "top_k": int(dflash["selector_top_k"]),
        "mask": int(dflash["mask_token_id"]),
        "taps": [int(i) + 1 for i in dflash["target_layer_ids"]],
        "vocab": int(config["vocab_size"]),
        "tap": tap,
    }


def expected_tensors(s):
    """Ares's name -> (SGLang's name, shape in SGLang's order)."""
    d, ff, hd = s["n_embd"], s["n_ff"], s["head_dim"]
    conv = 2 * s["conv_kernel"] * (d // s["conv_group"])
    out = {
        "fc.weight": ("fc.weight", (d, len(s["taps"]) * d)),
        "enc.output_norm.weight": ("hidden_norm.weight", (d,)),
        "output_norm.weight": ("norm.weight", (d,)),
        "selector_hidden.weight": ("candidate_selector.hidden_projection.weight", (s["rank"], d)),
        "selector_predecessor.weight":
            ("candidate_selector.predecessor_codebook", (s["vocab"], s["rank"])),
        "selector_successor.weight":
            ("candidate_selector.successor_codebook", (s["vocab"], s["rank"])),
    }
    shapes = {
        "input_layernorm.weight": (d,),
        "attention_conv.base_kernel": (2, s["conv_kernel"], d),
        "attention_conv.kernel_projection.weight": (conv, d),
        "self_attn.q_proj.weight": (s["n_head"] * hd, d),
        "self_attn.k_proj.weight": (s["n_head_kv"] * hd, d),
        "self_attn.v_proj.weight": (s["n_head_kv"] * hd, d),
        "self_attn.q_norm.weight": (hd,),
        "self_attn.k_norm.weight": (hd,),
        "self_attn.o_proj.weight": (d, s["n_head"] * hd),
        "post_attention_layernorm.weight": (d,),
        "mlp_conv.base_kernel": (2, s["conv_kernel"], d),
        "mlp_conv.kernel_projection.weight": (conv, d),
        "mlp.gate_proj.weight": (ff, d),
        "mlp.up_proj.weight": (ff, d),
        "mlp.down_proj.weight": (d, ff),
    }
    for layer in range(s["n_layer"]):
        for theirs, ours in LAYER_TENSORS.items():
            out[f"blk.{layer}.{ours}"] = (f"layers.{layer}.{theirs}", shapes[theirs])
    return out


def source_name(name):
    """A tensor name of the checkpoint without the `model.` that some exports put before it."""
    return name.removeprefix("model.")


class Target:
    """What the drafter takes from the model it drafts for."""

    def __init__(self, gguf, path):
        reader = gguf.GGUFReader(path)
        self.fields = reader.fields
        arch = self.string("general.architecture")
        self.arch = arch
        self.width = self.scalar(f"{arch}.embedding_length")
        layers = self.scalar(f"{arch}.block_count")
        nextn = self.fields.get(f"{arch}.nextn_predict_layers")
        self.layers = layers - (int(nextn.contents()) if nextn is not None else 0)
        self.n_tokens = len(self.fields["tokenizer.ggml.tokens"].data)
        sections = self.fields.get(f"{arch}.rope.dimension_sections")
        self.mrope = sections is not None and any(int(v) for v in sections.contents()[1:])
        context = self.fields.get(f"{arch}.context_length")
        experts = self.fields.get(f"{arch}.expert_count")
        self.is_qwen4_35b = target_is_35b(
            arch,
            int(context.contents()) if context is not None else None,
            int(experts.contents()) if experts is not None else None,
        )

    def string(self, key):
        return self.fields[key].contents()

    def scalar(self, key):
        if key not in self.fields:
            raise Refused(f"the target has no {key}")
        return int(self.fields[key].contents())

    def copy_tokenizer(self, gguf, writer):
        """Every `tokenizer.ggml.*` key but the mask token, as the target stores it."""
        for key, field in self.fields.items():
            if not key.startswith("tokenizer.ggml.") or key == "tokenizer.ggml.mask_token_id":
                continue
            kind = field.types[0]
            if kind == gguf.GGUFValueType.ARRAY:
                sub = field.types[-1]
                if sub == gguf.GGUFValueType.STRING:
                    values = [bytes(field.parts[i]) for i in field.data]
                else:
                    values = [v.item() if hasattr(v, "item") else v for v in field.contents()]
                writer.add_key_value(key, values, kind, sub_type=sub)
            elif kind == gguf.GGUFValueType.STRING:
                writer.add_key_value(key, bytes(field.parts[field.data[0]]), kind)
            else:
                writer.add_key_value(key, field.contents(), kind)


def write_metadata(gguf, writer, s, name, target):
    key = "dflash."
    writer.add_string("general.type", "model")
    writer.add_string("general.name", name)
    writer.add_uint32(key + "block_count", s["n_layer"])
    writer.add_uint32(key + "context_length", s["context"])
    writer.add_uint32(key + "embedding_length", s["n_embd"])
    writer.add_uint32(key + "feed_forward_length", s["n_ff"])
    writer.add_uint32(key + "attention.head_count", s["n_head"])
    writer.add_uint32(key + "attention.head_count_kv", s["n_head_kv"])
    writer.add_bool(key + "attention.causal", s["causal"])
    writer.add_float32(key + "rope.freq_base", s["rope_base"])
    writer.add_float32(key + "attention.layer_norm_rms_epsilon", s["eps"])
    writer.add_uint32(key + "attention.key_length", s["head_dim"])
    writer.add_uint32(key + "attention.value_length", s["head_dim"])
    writer.add_uint32(key + "block_size", s["block"])
    writer.add_uint32(key + "conv_kernel_size", s["conv_kernel"])
    writer.add_uint32(key + "conv_group_size", s["conv_group"])
    writer.add_uint32(key + "selector_rank", s["rank"])
    writer.add_uint32(key + "selector_top_k", s["top_k"])
    u32 = gguf.GGUFValueType.UINT32
    writer.add_key_value(key + "target_layers", s["taps"], gguf.GGUFValueType.ARRAY, sub_type=u32)
    if s["tap"] is not None:
        writer.add_string(key + "target_feature_tap", s["tap"])
    writer.add_uint32(key + "attention.sliding_window", s["window"])
    writer.add_key_value(key + "attention.sliding_window_pattern", [True] * s["n_layer"],
                         gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.BOOL)
    if target.mrope:
        # The drafter turns every pair with the position: degenerate sections, as llama.cpp
        # writes them for the drafter of a model with sections.
        writer.add_key_value(key + "rope.dimension_sections", [s["head_dim"] // 2, 0, 0, 0],
                             gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
    target.copy_tokenizer(gguf, writer)
    writer.add_uint32("tokenizer.ggml.mask_token_id", s["mask"])


def convert(args):
    import numpy as np  # noqa: PLC0415

    gguf = load_gguf_py(args.gguf_py)
    source = Path(args.source)
    check_source(source)
    config = json.loads((source / "config.json").read_text())
    s = drafter_shape(config)
    target = Target(gguf, args.target)
    if s["tap"] is None and target.is_qwen4_35b:
        s["tap"] = "attn_input"
    if target.width != s["n_embd"]:
        raise Refused(f"the drafter's width is {s['n_embd']}, the target's {target.width}")
    if target.n_tokens != s["vocab"]:
        raise Refused(f"the drafter has {s['vocab']} tokens, the target {target.n_tokens}")
    if max(s["taps"]) >= target.layers:
        raise Refused(f"the drafter reads layer {max(s['taps'])} of {target.layers}")
    if not 0 <= s["mask"] < s["vocab"]:
        raise Refused(f"mask token {s['mask']} of {s['vocab']} tokens")

    st_path = source / "model.safetensors"
    tensors = {source_name(n): v for n, v in read_safetensors(st_path).items()}
    wanted = expected_tensors(s)
    theirs = {sglang: ours for ours, (sglang, _) in wanted.items()}
    unknown = sorted(set(tensors) - set(theirs))
    if unknown:
        raise Refused(f"tensors this tool does not know: {unknown[:5]}")
    missing = sorted(set(theirs) - set(tensors))
    if missing:
        raise Refused(f"tensors the drafter lacks: {missing[:5]}")
    for ours, (sglang, shape) in wanted.items():
        dtype, got, _, _ = tensors[sglang]
        if got != shape:
            raise Refused(f"{sglang} has the shape {got}, not {shape}")
        if dtype not in ("BF16", "F32", "F16"):
            raise Refused(f"{sglang} is {dtype}")

    def values(sglang):
        """A tensor of the checkpoint as f32 (BF16, F16 and F32 are read)."""
        dtype, shape, offset, nbytes = tensors[sglang]
        raw = np.memmap(st_path, dtype=np.uint8, mode="r", offset=offset, shape=(nbytes,))
        if dtype == "BF16":
            bits = raw.view(np.uint16).astype(np.uint32) << 16
            return bits.view(np.float32).reshape(shape)
        kind = np.float16 if dtype == "F16" else np.float32
        return raw.view(kind).astype(np.float32).reshape(shape)

    def bf16(sglang):
        """A matrix as BF16: the file's bytes, or a wider float rounded (gguf-py's encoder)."""
        dtype, shape, offset, nbytes = tensors[sglang]
        if dtype != "BF16":
            return gguf.quants.quantize(values(sglang), gguf.GGMLQuantizationType.BF16)
        raw = np.memmap(st_path, dtype=np.uint8, mode="r", offset=offset, shape=(nbytes,))
        return raw.view(np.uint16).reshape(shape)

    name = args.name or default_name(source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    for t in types:
        if t not in TYPES:
            raise Refused(f"type {t}: the types are {', '.join(TYPES)}")
    if "q4_k_m" in types and not args.llama_quantize:
        raise Refused("q4_k_m is made by llama.cpp's llama-quantize: name it with --llama-quantize")
    written = {}
    for t in [t for t in ("bf16", "q8_0") if t in types or (t == "bf16" and "q4_k_m" in types)]:
        path = out_dir / f"{name}-{t.upper()}.gguf"
        writer = gguf.GGUFWriter(path, "dflash")
        write_metadata(gguf, writer, s, name, target)
        file_type = gguf.LlamaFileType.MOSTLY_BF16 if t == "bf16" else gguf.LlamaFileType.MOSTLY_Q8_0
        writer.add_uint32("general.file_type", int(file_type))
        writer.add_uint32("general.quantization_version", gguf.GGML_QUANT_VERSION)
        for ours, (sglang, shape) in wanted.items():
            if len(shape) != 2:
                # Norms and the convolutions' fixed weights: f32, as Ares reads them.
                writer.add_tensor(ours, np.ascontiguousarray(values(sglang)))
            elif t == "bf16":
                writer.add_tensor(ours, bf16(sglang), raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                q8 = gguf.quants.quantize(values(sglang), gguf.GGMLQuantizationType.Q8_0)
                writer.add_tensor(ours, q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        written[t] = path
        print(f"{path}: {path.stat().st_size / 2**20:.0f} MiB")
    if "q4_k_m" in types:
        path = out_dir / f"{name}-Q4_K_M.gguf"
        subprocess.run([args.llama_quantize, str(written["bf16"]), str(path), "Q4_K_M"], check=True)
        print(f"{path}: {path.stat().st_size / 2**20:.0f} MiB")
        if "bf16" not in types:
            written["bf16"].unlink()


def default_name(source):
    """`<base model>-DFlash2` from the README's front matter, else the directory's name."""
    readme = source / "README.md"
    if readme.is_file():
        match = re.search(r"^base_model:\s*(\S+)\s*$", readme.read_text(), re.MULTILINE)
        if match:
            return match.group(1).split("/")[-1] + "-DFlash2"
    return source.resolve().name


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="The guide: docs/user/models.md, \"Drafters\".",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("source", help="the drafter's directory: config.json, model.safetensors")
    parser.add_argument("target", help="the GGUF of the model it drafts for (its first part)")
    parser.add_argument("out", help="the directory the files are written to")
    parser.add_argument("--types", default="bf16,q8_0",
                        help=f"comma-separated, of {', '.join(TYPES)} (default bf16,q8_0)")
    parser.add_argument("--llama-quantize", help="llama.cpp's llama-quantize, for q4_k_m")
    parser.add_argument("--gguf-py", help="a llama.cpp checkout's gguf-py directory")
    parser.add_argument("--name", help="the files' name before the type")
    args = parser.parse_args()
    try:
        convert(args)
    except Refused as e:
        sys.exit(f"refused: {e}")


if __name__ == "__main__":
    main()
