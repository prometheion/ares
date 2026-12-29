#!/usr/bin/env python3
"""Fit and judge the trained guess from `qwen4exp_predict export` layers.

Usage:
  router_fit.py --self-test
  router_fit.py LAYER_DIR [--out FILE] [--workers N]

numpy only. A LAYER_DIR holds meta.json and the plain little-endian files
`qwen4exp_predict export --layer T` wrote for one target layer. For every
distance d = 1..4 of the layer the script:

- computes the logits of guesses (a), (b) and (c) from their router inputs and
  the exported router;
- fits ridge regressions (d) on the input of (c) and (e) on the input of (b),
  with the strength chosen by leave-one-text-out over the fitting texts, from
  1e-3 to 1e3 times the mean diagonal of XtX in steps of 10;
- keeps a pair's correction only when its out-of-fold logits find more of the
  picks that no tier held at K named on every fitting text held out and do not
  lower their precision; a pair not kept uses its plain guess;
- cuts (d) to rank 16 and 64 by singular values, refitting the truncation in
  every leave-one-text-out fold for the bars;
- sets the margin-curve bars on the out-of-fold logits of the fitting texts,
  prompt and generated rows separately, taking the last place on the curve
  where precision still reaches the target;
- judges (a)..(f) on the judging texts only, prompt and generated rows apart
  and each kind of text apart, at K, 2K and 3K named, and on the margin curve
  (with the judging precision beside each target).

`router_tables.py --merge DIR` pools the layer JSONs and writes the tables.
"""
import argparse
import json
import os

# Each forked worker handles one pair on one BLAS thread, so the pool uses
# the cores without oversubscribing them.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing
import numpy as np

SCALES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
CURVE_TARGETS = (0.5, 0.35, 0.2)

# Filled before the pool is forked; workers inherit the arrays.
STATE = {}


def parse_name(name):
    parts = name.split("-")
    if len(parts) < 2 or parts[0] not in ("fit", "judge"):
        raise ValueError(f"recording name {name!r} must start with fit- or judge-")
    return parts[0], parts[1]


def select_rows(arr, idx):
    if len(idx) == 0:
        return arr[:0]
    return arr[idx[0] : idx[0] + len(idx)]


def fold_gram(X, Y, folds):
    gs, cs = [], []
    for s, e in folds:
        Xk = X[s:e]
        Yk = Y[s:e]
        gs.append(Xk.T @ Xk)
        cs.append(Xk.T @ Yk)
    gtot = gs[0].copy()
    ctot = cs[0].copy()
    for k in range(1, len(folds)):
        gtot += gs[k]
        ctot += cs[k]
    return gs, cs, gtot, ctot


def fit_ridge(X, Y, folds, ranks=False):
    """Ridge from X to Y, strength by leave-one-text-out CV.

    Returns (lambda, B, out-of-fold correction logits), and when `ranks` is
    true also the out-of-fold logits from the rank-16 and rank-64 cuts made in
    each fold.
    """
    n_fit, n = X.shape
    e = Y.shape[1]
    gs, cs, gtot, ctot = fold_gram(X, Y, folds)
    diag_mean = float(np.trace(gtot)) / n
    errors = np.zeros(len(SCALES), dtype=np.float64)
    for k, (s, end) in enumerate(folds):
        gk = gtot - gs[k]
        ck = ctot - cs[k]
        xk = X[s:end]
        yk = Y[s:end]
        for li, scale in enumerate(SCALES):
            lam = scale * diag_mean
            a = gk.copy()
            a.flat[:: n + 1] += lam
            b = np.linalg.solve(a, ck)
            diff = yk - xk @ b
            errors[li] += float(np.sum(diff * diff, dtype=np.float64))
    best = int(np.argmin(errors))
    lam = SCALES[best] * diag_mean
    a = gtot.copy()
    a.flat[:: n + 1] += lam
    B = np.linalg.solve(a, ctot)
    oof = np.empty((n_fit, e), dtype=np.float32)
    oof16 = np.empty_like(oof) if ranks else None
    oof64 = np.empty_like(oof) if ranks else None
    for k, (s, end) in enumerate(folds):
        gk = gtot - gs[k]
        ck = ctot - cs[k]
        ak = gk.copy()
        ak.flat[:: n + 1] += lam
        bk = np.linalg.solve(ak, ck)
        xk = X[s:end]
        oof[s:end] = xk @ bk
        if ranks:
            b16, b64 = truncate_pair(bk)
            oof16[s:end] = xk @ b16
            oof64[s:end] = xk @ b64
    if ranks:
        return lam, B, oof, oof16, oof64
    return lam, B, oof


def truncate_pair(B):
    u, s, vt = np.linalg.svd(B, full_matrices=False)
    out = []
    for rank in (16, 64):
        r = min(rank, len(s))
        out.append((u[:, :r] * s[:r]) @ vt[:r, :])
    return out[0], out[1]


def _rank_and_masks(logits):
    n, e = logits.shape
    order = np.argsort(-logits, axis=1, kind="stable")
    rank = np.empty((n, e), dtype=np.int32)
    rank[np.arange(n)[:, None], order] = np.arange(e, dtype=np.int32)[None, :]
    return order, rank


def stats_at_width(logits, picks, tier, width):
    """Per row: cold picks, cold picks named, cold named in top width, those picked."""
    n, e = logits.shape
    order, rank = _rank_and_masks(logits)
    picked = np.zeros((n, e), dtype=bool)
    picked[np.arange(n)[:, None], picks] = True
    cold = tier == 0
    pick_cold = np.take_along_axis(cold, picks, axis=1)
    prank = np.take_along_axis(rank, picks, axis=1)
    found = ((prank < width) & pick_cold).sum(axis=1)
    cold_picks = pick_cold.sum(axis=1)
    top = order[:, :width]
    ct = np.take_along_axis(cold, top, axis=1)
    pt = np.take_along_axis(picked, top, axis=1)
    named = ct.sum(axis=1)
    used = (ct & pt).sum(axis=1)
    return cold_picks, found, named, used


def select_bars(logits, picks, tier, k):
    """Bar per target: last place on the sorted-margin curve with precision >= target."""
    n, e = logits.shape
    kth = np.partition(logits, e - k, axis=1)[:, e - k]
    margins = logits - kth[:, None]
    cold = tier == 0
    picked = np.zeros((n, e), dtype=bool)
    picked[np.arange(n)[:, None], picks] = True
    m = margins[cold]
    y = picked[cold]
    if len(m) == 0:
        return [float("inf")] * len(CURVE_TARGETS)
    order = np.argsort(-m, kind="stable")
    ms = m[order]
    cum = np.cumsum(y[order].astype(np.int64))
    counts = np.arange(1, len(ms) + 1, dtype=np.int64)
    precision = cum / counts
    bars = []
    for target in CURVE_TARGETS:
        ok = np.flatnonzero(precision >= target)
        if len(ok) == 0:
            bars.append(float("inf"))
        else:
            bars.append(float(ms[int(ok[-1])]))
    return bars


def judge_row_stats(logits, picks, tier, k, widths, bars_prompt, bars_gen, expert_bytes):
    n, e = logits.shape
    order, rank = _rank_and_masks(logits)
    picked = np.zeros((n, e), dtype=bool)
    picked[np.arange(n)[:, None], picks] = True
    cold = tier == 0
    pick_cold = np.take_along_axis(cold, picks, axis=1)
    prank = np.take_along_axis(rank, picks, axis=1)
    cold_picks = pick_cold.sum(axis=1)
    out = {"cold_picks": cold_picks}
    for w_idx, width in enumerate(widths):
        top = order[:, :width]
        ct = np.take_along_axis(cold, top, axis=1)
        pt = np.take_along_axis(picked, top, axis=1)
        out[f"named{w_idx}"] = ct.sum(axis=1)
        out[f"used{w_idx}"] = (ct & pt).sum(axis=1)
        out[f"found{w_idx}"] = ((prank < width) & pick_cold).sum(axis=1)
    kth = np.partition(logits, e - k, axis=1)[:, e - k]
    margins = logits - kth[:, None]
    pick_margin = np.take_along_axis(margins, picks, axis=1)
    for split, bars in (("prompt", bars_prompt), ("gen", bars_gen)):
        for b_idx, bar in enumerate(bars):
            selected = (margins >= bar) & cold
            used = selected & picked
            out[f"curve_{split}_found{b_idx}"] = (
                (pick_margin >= bar) & pick_cold
            ).sum(axis=1)
            out[f"curve_{split}_named{b_idx}"] = selected.sum(axis=1)
            out[f"curve_{split}_used{b_idx}"] = used.sum(axis=1)
            out[f"curve_{split}_waste{b_idx}"] = (
                (selected & ~picked).sum(axis=1).astype(np.int64)
            ) * expert_bytes
    return out


def group_metrics(logits, picks, tier, k, widths, bars_prompt, bars_gen, expert_bytes):
    st = judge_row_stats(
        logits, picks, tier, k, widths, bars_prompt, bars_gen, expert_bytes
    )
    result = {}
    for name, idx in STATE["groups"]:
        split = "gen" if name.endswith("-gen") else "prompt"
        g = {
            "rows": int(len(idx)),
            "cold_picks": int(st["cold_picks"][idx].sum()),
            "found": [int(st[f"found{i}"][idx].sum()) for i in range(len(widths))],
            "named": [int(st[f"named{i}"][idx].sum()) for i in range(len(widths))],
            "used": [int(st[f"used{i}"][idx].sum()) for i in range(len(widths))],
        }
        g["curve"] = {
            "found": [
                int(st[f"curve_{split}_found{i}"][idx].sum())
                for i in range(len(CURVE_TARGETS))
            ],
            "named": [
                int(st[f"curve_{split}_named{i}"][idx].sum())
                for i in range(len(CURVE_TARGETS))
            ],
            "used": [
                int(st[f"curve_{split}_used{i}"][idx].sum())
                for i in range(len(CURVE_TARGETS))
            ],
            "waste_bytes": [
                int(st[f"curve_{split}_waste{i}"][idx].sum())
                for i in range(len(CURVE_TARGETS))
            ],
            "picks": int(st["cold_picks"][idx].sum()),
            "rows": int(len(idx)),
        }
        result[name] = g
    return result


def wins(plain_logits, corrected_logits, picks, tier, k, folds):
    """Whether the correction wins on every fitting text left out in turn."""
    for s, end in folds:
        cp, pf, pn, pu = stats_at_width(
            plain_logits[s:end], picks[s:end], tier[s:end], k
        )
        _, cf, cn, cu = stats_at_width(
            corrected_logits[s:end], picks[s:end], tier[s:end], k
        )
        if int(cf.sum()) <= int(pf.sum()):
            return False
        plain_named = int(pn.sum())
        corr_named = int(cn.sum())
        if plain_named and corr_named:
            if int(cu.sum()) * plain_named < int(pu.sum()) * corr_named:
                return False
        elif corr_named == 0 and plain_named > 0:
            return False
    return True


def worker_pair(task):
    layer, d, variant = task
    k = STATE["k"]
    widths = (k, 2 * k, 3 * k)
    fit = STATE["fit_slice"]
    judge = STATE["judge_slice"]
    arrays = STATE["inputs"][d]
    WT = STATE["wt"]
    picks_fit = select_rows(STATE["picks"], fit)
    tier_fit = select_rows(STATE["tier"], fit)
    real_fit = select_rows(STATE["real"], fit)
    picks_judge = select_rows(STATE["picks"], judge)
    tier_judge = select_rows(STATE["tier"], judge)
    source = {"d": "c", "e": "b"}[variant]
    x_fit = select_rows(arrays[source], fit)
    x_judge = select_rows(arrays[source], judge)
    plain_fit = x_fit @ WT
    plain_judge = x_judge @ WT
    y = real_fit - plain_fit
    if variant == "d":
        lam, B, oof, oof16, oof64 = fit_ridge(x_fit, y, STATE["folds"], ranks=True)
        B16, B64 = truncate_pair(B)
    else:
        lam, B, oof = fit_ridge(x_fit, y, STATE["folds"], ranks=False)
    corrected = plain_fit + oof
    kept = wins(plain_fit, corrected, picks_fit, tier_fit, k, STATE["folds"])
    fit_logits = {variant: corrected if kept else plain_fit}
    judge_logits = {
        variant: plain_judge + x_judge @ B if kept else plain_judge
    }
    if variant == "d":
        for key in ("a", "b", "c"):
            fit_logits[key] = select_rows(arrays[key], fit) @ WT
            judge_logits[key] = select_rows(arrays[key], judge) @ WT
        if kept:
            fit_logits["f16"] = plain_fit + oof16
            fit_logits["f64"] = plain_fit + oof64
            judge_logits["f16"] = plain_judge + x_judge @ B16
            judge_logits["f64"] = plain_judge + x_judge @ B64
        else:
            fit_logits["f16"] = fit_logits["f64"] = fit_logits["c"]
            judge_logits["f16"] = judge_logits["f64"] = judge_logits["c"]
    metrics = {}
    rp = STATE["fit_prompt_local"]
    rg = STATE["fit_gen_local"]
    for name, fl in fit_logits.items():
        bp = select_bars(fl[rp], picks_fit[rp], tier_fit[rp], k)
        bg = select_bars(fl[rg], picks_fit[rg], tier_fit[rg], k)
        metrics[name] = group_metrics(
            judge_logits[name],
            picks_judge,
            tier_judge,
            k,
            widths,
            bp,
            bg,
            STATE["expert_bytes"],
        )
    return {
        "layer": layer,
        "d": d,
        "variant": variant,
        "kept": bool(kept),
        "lambda": float(lam),
        "metrics": metrics,
    }


def load_layer(dirpath):
    meta = json.load(open(os.path.join(dirpath, "meta.json")))
    n_embd = int(meta["n_embd"])
    e = int(meta["experts"])
    k = int(meta["used"])
    total = int(meta["rows"])
    expert_bytes = int(meta["expert_bytes"])

    def load(file, dtype, shape):
        return np.memmap(os.path.join(dirpath, file), dtype=dtype, mode="r", shape=shape)

    router = np.array(load("router.f32", "<f4", (e, n_embd)))
    wt = np.ascontiguousarray(router.T)
    real = load("real.f32", "<f4", (total, e))
    picks = load("picks.u32", "<u4", (total, k))
    tier = load("tier.u8", "u1", (total, e))
    inputs = {}
    for d in meta["distances"]:
        inputs[int(d)] = {
            "a": load(f"d{d}_a.f32", "<f4", (total, n_embd)),
            "b": load(f"d{d}_b.f32", "<f4", (total, n_embd)),
            "c": load(f"d{d}_c.f32", "<f4", (total, n_embd)),
        }
    fit_idx, judge_idx = [], []
    groups = {}
    fit_recordings = []
    for rec in meta["recordings"]:
        group, kind = parse_name(rec["name"])
        start = int(rec["start"])
        rows = int(rec["rows"])
        prompt_rows = int(rec["prompt_rows"])
        idx = np.arange(start, start + rows, dtype=np.int64)
        if group == "fit":
            fit_idx.append(idx)
            fit_recordings.append((start, start + rows, prompt_rows))
        else:
            judge_idx.append(idx)
            for split, lo, hi in (
                ("prompt", 0, prompt_rows),
                ("gen", prompt_rows, rows),
            ):
                groups.setdefault(f"{kind}-{split}", []).append(
                    np.arange(start + lo, start + hi, dtype=np.int64)
                )
    fit_idx = np.concatenate(fit_idx) if fit_idx else np.arange(0, dtype=np.int64)
    judge_idx = np.concatenate(judge_idx) if judge_idx else np.arange(0, dtype=np.int64)
    if len(fit_idx) and not (
        fit_idx[-1] - fit_idx[0] + 1 == len(fit_idx)
        and np.all(np.diff(fit_idx) == 1)
    ):
        raise ValueError("the fitting recordings must be contiguous in the export")
    if len(judge_idx) and not (
        judge_idx[-1] - judge_idx[0] + 1 == len(judge_idx)
        and np.all(np.diff(judge_idx) == 1)
    ):
        raise ValueError("the judging recordings must be contiguous in the export")
    fit_base = int(fit_idx[0]) if len(fit_idx) else 0
    fit_prompt_local, fit_gen_local = [], []
    for start, end, prompt_rows in fit_recordings:
        s = start - fit_base
        split = s + prompt_rows
        e = end - fit_base
        fit_prompt_local.append(np.arange(s, split, dtype=np.int64))
        fit_gen_local.append(np.arange(split, e, dtype=np.int64))
    fit_prompt_local = (
        np.concatenate(fit_prompt_local) if fit_prompt_local else np.arange(0, dtype=np.int64)
    )
    fit_gen_local = (
        np.concatenate(fit_gen_local) if fit_gen_local else np.arange(0, dtype=np.int64)
    )
    judge_pos = np.full(total, -1, dtype=np.int64)
    judge_pos[judge_idx] = np.arange(len(judge_idx), dtype=np.int64)
    group_list = []
    for key in sorted(groups):
        idx = np.concatenate(groups[key])
        group_list.append((key, judge_pos[idx]))
    folds = [(start - fit_base, end - fit_base) for start, end, _ in fit_recordings]
    return {
        "meta": meta,
        "wt": wt,
        "real": real,
        "picks": picks,
        "tier": tier,
        "inputs": inputs,
        "fit_idx": fit_idx,
        "judge_idx": judge_idx,
        "fit_prompt_local": fit_prompt_local,
        "fit_gen_local": fit_gen_local,
        "folds": folds,
        "groups": group_list,
        "expert_bytes": expert_bytes,
        "k": k,
        "e": e,
        "n_embd": n_embd,
        "total": total,
    }


def fit_layer(dirpath, workers):
    data = load_layer(dirpath)
    STATE.clear()
    STATE.update(
        {
            "wt": data["wt"],
            "real": data["real"],
            "picks": data["picks"],
            "tier": data["tier"],
            "inputs": data["inputs"],
            "folds": data["folds"],
            "groups": data["groups"],
            "expert_bytes": data["expert_bytes"],
            "k": data["k"],
            "fit_slice": data["fit_idx"],
            "judge_slice": data["judge_idx"],
            "fit_prompt_local": data["fit_prompt_local"],
            "fit_gen_local": data["fit_gen_local"],
        }
    )
    tasks = []
    layer = int(data["meta"]["layer"])
    for d in data["meta"]["distances"]:
        tasks.append((layer, int(d), "d"))
        tasks.append((layer, int(d), "e"))
    workers = max(1, min(workers or 1, len(tasks)))
    if workers == 1 or len(tasks) <= 1:
        results = [worker_pair(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(workers) as pool:
            results = pool.map(worker_pair, tasks)
    return results


def merge_layer(results, meta):
    n_embd = int(meta["n_embd"])
    e = int(meta["experts"])
    pairs = {}
    for r in results:
        key = (int(r["layer"]), int(r["d"]))
        p = pairs.setdefault(
            key,
            {
                "layer": key[0],
                "d": key[1],
                "lambda_d": None,
                "lambda_e": None,
                "kept_d": False,
                "kept_e": False,
                "metrics": {},
            },
        )
        p["metrics"].update(r["metrics"])
        if r["variant"] == "d":
            p["kept_d"] = bool(r["kept"])
            p["lambda_d"] = float(r["lambda"])
        else:
            p["kept_e"] = bool(r["kept"])
            p["lambda_e"] = float(r["lambda"])
    out_pairs = []
    for key in sorted(pairs):
        p = pairs[key]
        p["bytes"] = {
            "dense": n_embd * e * 4,
            "rank16": 16 * (n_embd + e) * 4,
            "rank64": 64 * (n_embd + e) * 4,
        }
        out_pairs.append(p)
    return {
        "layer": int(meta["layer"]),
        "n_embd": n_embd,
        "experts": e,
        "used": int(meta["used"]),
        "rows": int(meta["rows"]),
        "distances": [int(d) for d in meta["distances"]],
        "pairs": out_pairs,
    }


def self_test():
    rng = np.random.default_rng(5)
    n, e, k = 24, 8, 2
    texts = 6
    per = 70
    rows_j = 90
    W = rng.standard_normal((e, n)).astype(np.float32) * 0.4
    WT = np.ascontiguousarray(W.T)
    B_true = (
        rng.standard_normal((n, 2)).astype(np.float32)
        @ rng.standard_normal((2, e)).astype(np.float32)
    ) * 0.8
    X_fit = rng.standard_normal((texts * per, n)).astype(np.float32)
    X_judge = rng.standard_normal((rows_j, n)).astype(np.float32)
    logits_fit = X_fit @ WT + X_fit @ B_true
    logits_judge = X_judge @ WT + X_judge @ B_true
    picks_fit = np.argsort(-logits_fit, axis=1, kind="stable")[:, :k].astype(np.uint32)
    picks_judge = np.argsort(-logits_judge, axis=1, kind="stable")[:, :k].astype(np.uint32)
    tier_fit = rng.choice(np.array([0, 0, 0, 1, 2], dtype=np.uint8), size=(texts * per, e))
    tier_judge = rng.choice(np.array([0, 0, 0, 1, 2], dtype=np.uint8), size=(rows_j, e))
    folds = [(t * per, (t + 1) * per) for t in range(texts)]
    # A real low-rank correction is found again.
    plain_fit = X_fit @ WT
    Y = logits_fit - plain_fit
    lam, B, oof, oof16, oof64 = fit_ridge(X_fit, Y, folds, ranks=True)
    rel = np.linalg.norm(B - B_true) / np.linalg.norm(B_true)
    assert rel < 0.05, f"the fitted correction is off by {rel:.3f} of the true one"
    assert wins(plain_fit, plain_fit + oof, picks_fit, tier_fit, k, folds), (
        "a real correction must win"
    )
    plain_judge = X_judge @ WT
    corr_judge = plain_judge + X_judge @ B
    cp0, pf0, _, _ = stats_at_width(plain_judge, picks_judge, tier_judge, k)
    _, cf0, _, _ = stats_at_width(corr_judge, picks_judge, tier_judge, k)
    assert cf0.sum() > pf0.sum(), "the real correction names more of the cold picks"
    u, s, vt = np.linalg.svd(B, full_matrices=False)
    rank2 = (u[:, :2] * s[:2]) @ vt[:2, :]
    rel2 = np.linalg.norm(rank2 - B_true) / np.linalg.norm(B_true)
    assert rel2 < 0.05, f"rank 2 keeps the correction within {rel2:.3f}"
    assert oof16.shape == oof.shape and oof64.shape == oof.shape
    # Pure noise: no pair is kept.
    for seed in range(5):
        nrng = np.random.default_rng(100 + seed)
        Y_noise = nrng.standard_normal(Y.shape).astype(np.float32)
        _, _, oofn = fit_ridge(X_fit, Y_noise, folds, ranks=False)
        assert not wins(plain_fit, plain_fit + oofn, picks_fit, tier_fit, k, folds), (
            f"noise seed {seed} kept a pair"
        )
    # Hand-made case for the bars and the counting.
    logits = np.array([[5, 4, 3, 2, 1, 0]], dtype=np.float32)
    picks = np.array([[0, 1]], dtype=np.uint32)
    tier = np.zeros((1, 6), dtype=np.uint8)
    bars = select_bars(logits, picks, tier, 2)
    assert np.allclose(bars, [-2.0, -3.0, -4.0]), f"bars {bars}"
    logits2 = np.array([[5, 4, 3, 2, 1], [5, 4, 3, 2, 1]], dtype=np.float32)
    picks2 = np.array([[0, 1], [2, 3]], dtype=np.uint32)
    tier2 = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=np.uint8)
    cp, found, named, used = stats_at_width(logits2, picks2, tier2, 2)
    assert (int(cp.sum()), int(found.sum()), int(named.sum()), int(used.sum())) == (
        2,
        1,
        3,
        1,
    ), (cp, found, named, used)
    st = judge_row_stats(
        logits2, picks2, tier2, 2, (2, 4, 6), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10
    )
    assert int(st["curve_prompt_found0"].sum()) == 1
    assert int(st["curve_prompt_named0"].sum()) == 3
    assert int(st["curve_prompt_used0"].sum()) == 1
    assert int(st["curve_prompt_waste0"].sum()) == 20
    print("self-test OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("layer_dir", nargs="?")
    p.add_argument("--out")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.layer_dir:
        p.error("LAYER_DIR is needed")
    results = fit_layer(args.layer_dir, args.workers)
    meta = json.load(open(os.path.join(args.layer_dir, "meta.json")))
    merged = merge_layer(results, meta)
    text = json.dumps(merged, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    print(
        f"layer {merged['layer']}: {len(results)} fits, kept d "
        f"{sum(p['kept_d'] for p in merged['pairs'])} and e "
        f"{sum(p['kept_e'] for p in merged['pairs'])} of {len(merged['pairs'])} pairs",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
