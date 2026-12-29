#!/usr/bin/env python3
"""Fit and judge the trained guess from `qwen4exp_predict export` layers.

Usage:
  router_fit.py --self-test
  router_fit.py LAYER_DIR [--out FILE] [--workers N]
  router_fit.py --merge DIR [--out SUMMARY.json] [--tables FILE] [--model NAME]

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

`--merge DIR` pools all layer-*.json files of a results directory into one
summary JSON and, with `--tables`, writes the markdown tables.
"""
import json
import os
import sys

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
    n = len(idx)
    if n == 0:
        return arr[:0]
    if idx[0] == 0 and idx[-1] == n - 1:
        return arr[:n]
    if idx[-1] - idx[0] + 1 == n:
        return arr[idx[0] : idx[-1] + 1]
    return arr[idx]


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


def truncate(B, rank):
    u, s, vt = np.linalg.svd(B, full_matrices=False)
    r = min(rank, len(s))
    return (u[:, :r] * s[:r]) @ vt[:r, :]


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


def bars_for_fit(logits_fit, picks_fit, tier_fit, k):
    rows_prompt = STATE["fit_prompt_local"]
    rows_gen = STATE["fit_gen_local"]
    return (
        select_bars(
            logits_fit[rows_prompt],
            picks_fit[rows_prompt],
            tier_fit[rows_prompt],
            k,
        ),
        select_bars(
            logits_fit[rows_gen],
            picks_fit[rows_gen],
            tier_fit[rows_gen],
            k,
        ),
    )


def evaluate_variants(
    fit_logits, judge_logits, picks_fit, tier_fit, picks_judge, tier_judge, k, widths
):
    metrics = {}
    for name, fl in fit_logits.items():
        bp, bg = bars_for_fit(fl, picks_fit, tier_fit, k)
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
    return metrics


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
    b_fit = select_rows(arrays["b"], fit)
    logits_b_fit = b_fit @ WT
    if variant == "d":
        a_fit = select_rows(arrays["a"], fit)
        c_fit = select_rows(arrays["c"], fit)
        logits_a_fit = a_fit @ WT
        logits_c_fit = c_fit @ WT
        a_judge = select_rows(arrays["a"], judge)
        b_judge = select_rows(arrays["b"], judge)
        c_judge = select_rows(arrays["c"], judge)
        picks_judge = select_rows(STATE["picks"], judge)
        tier_judge = select_rows(STATE["tier"], judge)
        logits_a_judge = a_judge @ WT
        logits_b_judge = b_judge @ WT
        logits_c_judge = c_judge @ WT
        Y = real_fit - logits_c_fit
        lam, B, oof, oof16, oof64 = fit_ridge(c_fit, Y, STATE["folds"], ranks=True)
        corrected = logits_c_fit + oof
        kept = wins(logits_c_fit, corrected, picks_fit, tier_fit, k, STATE["folds"])
        if kept:
            fit_d = corrected
            fit_f16 = logits_c_fit + oof16
            fit_f64 = logits_c_fit + oof64
            B16, B64 = truncate_pair(B)
            judge_d = logits_c_judge + c_judge @ B
            judge_f16 = logits_c_judge + c_judge @ B16
            judge_f64 = logits_c_judge + c_judge @ B64
        else:
            fit_d = logits_c_fit
            fit_f16 = logits_c_fit
            fit_f64 = logits_c_fit
            judge_d = logits_c_judge
            judge_f16 = logits_c_judge
            judge_f64 = logits_c_judge
        fit_logits = {
            "a": logits_a_fit,
            "b": logits_b_fit,
            "c": logits_c_fit,
            "d": fit_d,
            "f16": fit_f16,
            "f64": fit_f64,
        }
        judge_logits = {
            "a": logits_a_judge,
            "b": logits_b_judge,
            "c": logits_c_judge,
            "d": judge_d,
            "f16": judge_f16,
            "f64": judge_f64,
        }
        metrics = evaluate_variants(
            fit_logits,
            judge_logits,
            picks_fit,
            tier_fit,
            picks_judge,
            tier_judge,
            k,
            widths,
        )
        return {
            "layer": layer,
            "d": d,
            "variant": "d",
            "kept": bool(kept),
            "lambda": float(lam),
            "metrics": metrics,
        }
    picks_judge = select_rows(STATE["picks"], judge)
    tier_judge = select_rows(STATE["tier"], judge)
    b_judge = select_rows(arrays["b"], judge)
    logits_b_judge = b_judge @ WT
    Y = real_fit - logits_b_fit
    lam, B, oof = fit_ridge(b_fit, Y, STATE["folds"], ranks=False)
    corrected = logits_b_fit + oof
    kept = wins(logits_b_fit, corrected, picks_fit, tier_fit, k, STATE["folds"])
    if kept:
        fit_e = corrected
        judge_e = logits_b_judge + b_judge @ B
    else:
        fit_e = logits_b_fit
        judge_e = logits_b_judge
    metrics = evaluate_variants(
        {"e": fit_e},
        {"e": judge_e},
        picks_fit,
        tier_fit,
        picks_judge,
        tier_judge,
        k,
        widths,
    )
    return {
        "layer": layer,
        "d": d,
        "variant": "e",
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
    import glob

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
            d = int(p["d"])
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
        "kept": {str(d): v for d, v in sorted(kept.items())},
        "pairs": {str(d): v for d, v in sorted(pairs.items())},
        "bytes": bytes_tot,
        "agg": agg,
    }


def pct(a, b):
    return float("nan") if b == 0 else 100.0 * a / b


def pooled(agg, d, var, group):
    """Sum one judging group (kind-prompt or kind-gen) over layers."""
    groups = agg.get(d) if d in agg else agg[str(d)]
    groups = groups[var]
    m = groups.get(group)
    if m is None:
        return None
    return {
        "cold_picks": m["cold_picks"],
        "found": m["found"],
        "named": m["named"],
        "used": m["used"],
        "curve": m["curve"],
    }


def aggregate_variant(s, d, var, split, kinds):
    tot_cp = tot_f = tot_n = tot_u = 0
    for kind in kinds:
        m = pooled(s["agg"], d, var, f"{kind}-{split}")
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
        m = pooled(s["agg"], d, "d", f"{kind}-{split}")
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
    out.append(
        f"Generated rows (decode) lead: K = {K} named, all judging texts pooled "
        "(share of missing picks named / share of named cold experts picked, %):"
    )
    out.append("")
    out.append(
        "| d | " + " | ".join(vars4) + " | untrained recall | untrained precision |"
    )
    out.append("|---|" + "---|" * (len(vars4) + 2))
    for d in sorted(s["agg"]):
        cells = []
        values = {}
        for v in vars4:
            values[v] = aggregate_variant(s, d, v, "gen", kinds)
            cp, f, n, u = values[v]
            cells.append(f"{pct(f, cp):.1f}/{pct(u, n):.1f}")

        def untrained(metric):
            a_cp, a_f, a_n, a_u = values["a"]
            c_cp, c_f, c_n, c_u = values["c"]
            d_cp, d_f, d_n, d_u = values["d"]
            if metric == "r":
                a, c, df = a_f / a_cp, c_f / c_cp, d_f / d_cp
            else:
                a, c, df = a_u / a_n, c_u / c_n, d_u / d_n
            gain = df - a
            return float("nan") if gain == 0 else 100.0 * (c - a) / gain

        out.append(
            f"| {d} | "
            + " | ".join(cells)
            + f" | {untrained('r'):.0f} % | {untrained('p'):.0f} % |"
        )
    out.append("")
    out.append(
        f"By kind, retained d, K = {K} named (G named/picked %, then P named/picked %):"
    )
    out.append("")
    out.append("| d | " + " | ".join(kinds) + " |")
    out.append("|---|" + "---|" * len(kinds))
    for d in sorted(s["agg"]):
        cells = []
        for kind in kinds:
            parts = []
            for split in ("gen", "prompt"):
                m = pooled(s["agg"], d, "d", f"{kind}-{split}")
                if m is None:
                    parts.append("--")
                else:
                    parts.append(
                        f"{pct(m['found'][0], m['cold_picks']):.1f}/{pct(m['used'][0], m['named'][0]):.1f}"
                    )
            cells.append(f"G {parts[0]}; P {parts[1]}")
        out.append(f"| {d} | " + " | ".join(cells) + " |")
    out.append("")
    out.append(
        f"Prompt rows second (a prompt reads an expert once for many rows): K = {K} named, "
        "all judging texts pooled (share of missing picks named / share of named cold experts picked, %):"
    )
    out.append("")
    out.append(
        "| d | " + " | ".join(vars4) + " | untrained recall | untrained precision |"
    )
    out.append("|---|" + "---|" * (len(vars4) + 2))
    for d in sorted(s["agg"]):
        cells = []
        values = {}
        for v in vars4:
            values[v] = aggregate_variant(s, d, v, "prompt", kinds)
            cp, f, n, u = values[v]
            cells.append(f"{pct(f, cp):.1f}/{pct(u, n):.1f}")

        def untrained(metric):
            a_cp, a_f, a_n, a_u = values["a"]
            c_cp, c_f, c_n, c_u = values["c"]
            d_cp, d_f, d_n, d_u = values["d"]
            if metric == "r":
                a, c, df = a_f / a_cp, c_f / c_cp, d_f / d_cp
            else:
                a, c, df = a_u / a_n, c_u / c_n, d_u / d_n
            gain = df - a
            return float("nan") if gain == 0 else 100.0 * (c - a) / gain

        out.append(
            f"| {d} | "
            + " | ".join(cells)
            + f" | {untrained('r'):.0f} % | {untrained('p'):.0f} % |"
        )
    out.append("")
    out.append(
        "Margin curve of retained d: bar from out-of-fold fitting logits, prompt and generated apart; "
        "cell is G named % / picked % / wasted MB per token; P likewise (target precision 50, 35, 20 %):"
    )
    out.append("")
    out.append("| d | 50% | 35% | 20% |")
    out.append("|---|---|---|---|")
    for d in sorted(s["agg"]):
        cells = []
        for i in range(len(CURVE_TARGETS)):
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
        "Pairs kept (d, e): "
        + ", ".join(f"d={d}: {kp[str(d)][0]}/{pp[str(d)]}" for d in sorted(s["kept"]))
        + "."
    )
    out.append(
        f"Correction files for kept d pairs: dense f32 {s['bytes']['dense']/1e6:.0f} MB; "
        f"rank 16 factored {s['bytes']['rank16']/1e6:.1f} MB; "
        f"rank 64 factored {s['bytes']['rank64']/1e6:.1f} MB."
    )
    out.append("")
    return out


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
    rank2 = truncate(B, 2)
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
    args = sys.argv[1:]
    if "--self-test" in args:
        self_test()
        return
    if "--merge" in args:
        i = args.index("--merge")
        if i + 1 >= len(args):
            raise SystemExit("--merge needs a results directory")
        dirpath = args[i + 1]
        out = tables = None
        name = os.path.basename(os.path.normpath(dirpath))
        j = 1
        while j < len(args):
            if args[j] == "--out" and j + 1 < len(args):
                out = args[j + 1]
                j += 2
            elif args[j] == "--tables" and j + 1 < len(args):
                tables = args[j + 1]
                j += 2
            elif args[j] == "--model" and j + 1 < len(args):
                name = args[j + 1]
                j += 2
            elif j in (i, i + 1):
                j += 1
            else:
                print(f"unknown argument {args[j]!r}", file=sys.stderr)
                sys.exit(2)
        summary = merge_dir(dirpath, name)
        if out:
            with open(out, "w") as f:
                json.dump(summary, f, indent=1)
        if tables:
            with open(tables, "w") as f:
                f.write("\n".join(table_lines(summary)) + "\n")
        return
    if not args:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)
    layer_dir = args[0]
    out = None
    workers = os.cpu_count() or 1
    i = 1
    while i < len(args):
        if args[i] == "--out" and i + 1 < len(args):
            out = args[i + 1]
            i += 2
        elif args[i] == "--workers" and i + 1 < len(args):
            workers = int(args[i + 1])
            i += 2
        else:
            print(f"unknown argument {args[i]!r}", file=sys.stderr)
            sys.exit(2)
    results = fit_layer(layer_dir, workers)
    meta = json.load(open(os.path.join(layer_dir, "meta.json")))
    merged = merge_layer(results, meta)
    text = json.dumps(merged, indent=1)
    if out:
        with open(out, "w") as f:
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
