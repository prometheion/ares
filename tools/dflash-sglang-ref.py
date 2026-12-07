#!/usr/bin/env python3
"""SGLang's computation of a DFlash2 drafter written out in numpy, from the safetensors and
config.json alone (never the GGUF), for `crates/model/tests/dflash.rs`
(`the_reference_computes_what_sglang_computes`), which runs Ares's CPU reference on the file
`tools/dflash-gguf.py` made from the same drafter and compares.

    python3 -I tools/dflash-sglang-ref.py SOURCE_DIR WORK_DIR [CONTEXT] [HEADN] [NEWEST]

Written from SGLang (https://github.com/sgl-project/sglang, commit
703e763d5f3af75ea3587275d79155c28d3c5d4f, Apache-2.0; THIRD-PARTY-NOTICES):
python/sglang/srt/models/dflash.py (`DFlash2DraftModel`, `DFlashGroupedConv`,
`CandidateSelector`, `_get_dflash_attention_type`) and
python/sglang/srt/speculative/dflash_worker_v2.py (the context's keys and values: `kv_proj_only`,
`apply_k_norm`, `apply_k_rope`; the candidates of rows 1 to block - 1, the newest token as the
first position's predecessor). No code is copied; the computation is SGLang's.

CONTEXT rows of context (default 40) with random taps, a random anchor and mask row (the
drafter has no embedding of its own) and a random head of HEADN rows (default 4096) stand in for
the target; NEWEST (default 5) is the newest token. The seed is fixed. WORK_DIR gets the inputs,
`taps.f32`, `anchor.f32`, `mask.f32`, `head.f32` and `shape.u32` (CONTEXT and NEWEST), and what
SGLang computes: `hidden.f32` (the block's final hidden states), `tokens.u32` (the candidates of
each position, best first), `scores.f32` (the selector's scores as Ares keeps them: one row for
the first position, a row per candidate before for the others) and `chain.u32` (the greedy walk).
Little-endian, as numpy writes them on x86 and ARM. Needs Python 3 with numpy; a few minutes on
the 35B's drafter.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
src, work = Path(sys.argv[1]), Path(sys.argv[2])
CONTEXT = int(sys.argv[3]) if len(sys.argv) > 3 else 40
HEADN = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
NEWEST = int(sys.argv[5]) if len(sys.argv) > 5 else 5
work.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "config.json").read_text())
dc = cfg["dflash_config"]
st = src / "model.safetensors"
with open(st, "rb") as f:
    (n,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(n))


def T(name):
    info = header[name]
    a, b = info["data_offsets"]
    raw = np.memmap(st, dtype=np.uint8, mode="r", offset=8 + n + a, shape=(b - a,))
    assert info["dtype"] == "BF16"
    return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])


D = cfg["hidden_size"]
H, KV, HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
EPS = cfg["rms_norm_eps"]
THETA = cfg["rope_parameters"]["rope_theta"]
B = dc["block_size"]
TAPS = len(dc["target_layer_ids"])
K = dc["selector_top_k"]
# _get_dflash_attention_type: `is_causal` when the config says it, else a sliding layer is causal
# and a full one is not.
SLIDING = all(t == "sliding_attention" for t in cfg.get("layer_types") or ["full_attention"])
CAUSAL = SLIDING if cfg.get("is_causal") is None else bool(cfg["is_causal"])
WINDOW_LEFT = cfg["sliding_window"] - 1  # SGLang stores window_left = sliding_window - 1
L = cfg["num_hidden_layers"]
G = dc["conv_group_size"]
NG = D // G
TK = dc["conv_kernel_size"]
f64 = np.float64


def rms(x, w):
    x = x.astype(f64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rope(x, pos):  # x [rows, heads, HD], neox: pairs (i, i + HD/2)
    half = HD // 2
    inv = THETA ** (-np.arange(half, dtype=f64) * 2 / HD)
    ang = pos[:, None].astype(f64) * inv[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


def grouped_conv(h, delta, base):
    # _grouped_conv: h [rows, D]; delta [rows, taps, groups]; base [taps, D]
    rows = h.shape[0]
    blocks = h.reshape(rows, NG, G)
    coef = base.reshape(1, TK, NG, G) + delta[..., None]
    out = coef[:, 0] * blocks
    position = np.arange(rows) % B
    for tap in range(1, TK):
        shifted = np.zeros_like(blocks)
        shifted[tap:] = blocks[:-tap]
        shifted = np.where((position >= tap)[:, None, None], shifted, 0)
        out = out + coef[:, tap] * shifted
    return out.reshape(rows, D)


def prepare(conv, h):
    coefs = (h @ T(conv + ".kernel_projection.weight").T.astype(f64)).reshape(h.shape[0], 2, TK, NG)
    base = T(conv + ".base_kernel").astype(f64)
    return grouped_conv(h, coefs[:, 0], base[0]), (coefs[:, 1], base[1])


def finish(h, kernel):
    return grouped_conv(h, kernel[0], kernel[1])


rng = np.random.default_rng(20261206)
taps = rng.standard_normal((CONTEXT, TAPS * D)).astype(np.float32)
anchor = (rng.standard_normal(D) * 0.02).astype(np.float32)
mask = (rng.standard_normal(D) * 0.02).astype(np.float32)
head = (rng.standard_normal((HEADN, D)) * (4.0 / np.sqrt(D))).astype(np.float32)
for name, a in [("taps", taps), ("anchor", anchor), ("mask", mask), ("head", head)]:
    a.tofile(work / f"{name}.f32")

# Context K/V (the worker's materialization): g = hidden_norm(fc(taps)).
g = rms(taps.astype(f64) @ T("fc.weight").T.astype(f64), T("hidden_norm.weight"))
ctx_pos = np.arange(CONTEXT)
cache = []
for l in range(L):
    p = f"layers.{l}.self_attn."
    k = (g @ T(p + "k_proj.weight").T.astype(f64)).reshape(CONTEXT, KV, HD)
    v = (g @ T(p + "v_proj.weight").T.astype(f64)).reshape(CONTEXT, KV, HD)
    k = rope(rms(k, T(p + "k_norm.weight")), ctx_pos)
    cache.append((k, v))

# The block [anchor, mask x (B-1)] at positions CONTEXT .. CONTEXT+B-1.
pos = CONTEXT + np.arange(B)
hidden = np.stack([anchor] + [mask] * (B - 1)).astype(f64)
residual = None
for l in range(L):
    p = f"layers.{l}."
    if residual is None:
        residual = hidden
        h = rms(hidden, T(p + "input_layernorm.weight"))
    else:
        residual = hidden + residual
        h = rms(residual, T(p + "input_layernorm.weight"))
    h, akernel = prepare(p + "attention_conv", h)
    a = p + "self_attn."
    q = rope(rms((h @ T(a + "q_proj.weight").T.astype(f64)).reshape(B, H, HD), T(a + "q_norm.weight")), pos)
    k = rope(rms((h @ T(a + "k_proj.weight").T.astype(f64)).reshape(B, KV, HD), T(a + "k_norm.weight")), pos)
    v = (h @ T(a + "v_proj.weight").T.astype(f64)).reshape(B, KV, HD)
    ck, cv = cache[l]
    allk = np.concatenate([ck, k]); allv = np.concatenate([cv, v]); allpos = np.concatenate([ctx_pos, pos])
    o = np.zeros((B, H, HD))
    for r in range(B):
        seen = (allpos >= pos[r] - WINDOW_LEFT) & ((allpos <= pos[r]) if CAUSAL else (allpos < CONTEXT + B))
        for hh in range(H):
            kh = hh // (H // KV)
            s = allk[seen, kh] @ q[r, hh] / np.sqrt(HD)
            w = np.exp(s - s.max()); w /= w.sum()
            o[r, hh] = w @ allv[seen, kh]
    attn = o.reshape(B, H * HD) @ T(a + "o_proj.weight").T.astype(f64)
    x = finish(attn, akernel)
    residual = x + residual
    h = rms(residual, T(p + "post_attention_layernorm.weight"))
    h, mkernel = prepare(p + "mlp_conv", h)
    gate = h @ T(p + "mlp.gate_proj.weight").T.astype(f64)
    up = h @ T(p + "mlp.up_proj.weight").T.astype(f64)
    m = (gate / (1 + np.exp(-gate)) * up) @ T(p + "mlp.down_proj.weight").T.astype(f64)
    hidden = finish(m, mkernel)
final = rms(hidden + residual, T("norm.weight"))

pred = final[1:]
logits = pred @ head.T.astype(f64)
cand = np.argsort(-logits, axis=1, kind="stable")[:, :K]
unary = np.take_along_axis(logits, cand, 1)
gate = pred @ T("candidate_selector.hidden_projection.weight").T.astype(f64)
succ = T("candidate_selector.successor_codebook")
predc = T("candidate_selector.predecessor_codebook")
keys = succ[cand].astype(f64)  # [7, K, R]
pred_ids = np.concatenate([np.full((1, K), NEWEST), cand[:-1]])
preds = predc[pred_ids].astype(f64)  # [7, K, R]
scores = unary[:, None, :] + np.einsum("lpr,lcr->lpc", preds * gate[:, None, :], keys)
chain, before = [], 0
for e in range(B - 1):
    best = int(np.argmax(scores[e, before]))
    chain.append(int(cand[e, best]))
    before = best
# Ares keeps one row of scores for the first position (its predecessor is the newest token alone).
ares_scores = np.concatenate([scores[0, 0].ravel(), scores[1:].ravel()])
for name, a in [("hidden", final.astype(np.float32)), ("scores", ares_scores.astype(np.float32)),
                ("tokens", cand.astype(np.uint32)), ("chain", np.array(chain, np.uint32)),
                ("shape", np.array([CONTEXT, NEWEST], np.uint32))]:
    a.tofile(work / f"{name}.u32" if a.dtype == np.uint32 else work / f"{name}.f32")
print("chain", chain)
