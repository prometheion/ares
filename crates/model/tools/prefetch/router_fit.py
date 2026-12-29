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
  picks that no tier held at K named than the plain guess, without lowering
  their precision; a pair not kept uses its plain guess;
- cuts (d) to rank 16 and 64 by singular values;
- judges (a)..(f) on the judging texts only, prompt and generated rows apart
  and each kind of text apart, at K, 2K and 3K named, and on the margin curve
  whose bars are set on the fitting texts for 50, 35 and 20 % of the named
  cold experts being used.
"""
import json
import os
import sys

# Reference BLAS here is single-threaded and slow; a process a pair uses one
# BLAS thread and the pool uses the cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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


def fit_ridge(X, Y, folds):
    """Ridge from X to Y, strength by leave-one-text-out CV.

    Returns (lambda chosen, B, out-of-fold correction logits on X).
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
    for k, (s, end) in enumerate(folds):
        gk = gtot - gs[k]
        ck = ctot - cs[k]
        ak = gk.copy()
        ak.flat[:: n + 1] += lam
        bk = np.linalg.solve(ak, ck)
        oof[s:end] = X[s:end] @ bk
    return lam, B, oof


def truncate(B, rank):
    u, s, vt = np.linalg.svd(B, full_matrices=False)
    r = min(rank, len(s))
    return (u[:, :r] * s[:r]) @ vt[:r, :]


def _rank_and_masks(logits, picks):
    n, e = logits.shape
    order = np.argsort(-logits, axis=1, kind="stable")
    rank = np.empty((n, e), dtype=np.int32)
    rank[np.arange(n)[:, None], order] = np.arange(e, dtype=np.int32)[None, :]
    return order, rank


def stats_at_width(logits, picks, tier, width):
    """Per row: cold picks, cold picks named, cold named in top width, those picked."""
    n, e = logits.shape
    order, rank = _rank_and_masks(logits, picks)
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
        idx = int(np.argmin(np.abs(precision - target)))
        bars.append(float(ms[idx]))
    return bars


def judge_row_stats(logits, picks, tier, k, widths, bars, expert_bytes):
    n, e = logits.shape
    order, rank = _rank_and_masks(logits, picks)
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
    for b_idx, bar in enumerate(bars):
        selected = (margins >= bar) & cold
        used = selected & picked
        out[f"curve_found{b_idx}"] = ((pick_margin >= bar) & pick_cold).sum(axis=1)
        out[f"curve_named{b_idx}"] = selected.sum(axis=1)
        out[f"curve_used{b_idx}"] = used.sum(axis=1)
        out[f"curve_waste{b_idx}"] = ((selected & ~picked).sum(axis=1).astype(np.int64)) * expert_bytes
    return out


def group_metrics(logits, picks, tier, k, widths, bars, expert_bytes):
    st = judge_row_stats(logits, picks, tier, k, widths, bars, expert_bytes)
    result = {}
    for name, idx in STATE["groups"]:
        g = {}
        g["rows"] = int(len(idx))
        g["cold_picks"] = int(st["cold_picks"][idx].sum())
        g["found"] = [int(st[f"found{i}"][idx].sum()) for i in range(len(widths))]
        g["named"] = [int(st[f"named{i}"][idx].sum()) for i in range(len(widths))]
        g["used"] = [int(st[f"used{i}"][idx].sum()) for i in range(len(widths))]
        g["curve"] = {
            "found": [int(st[f"curve_found{i}"][idx].sum()) for i in range(len(bars))],
            "named": [int(st[f"curve_named{i}"][idx].sum()) for i in range(len(bars))],
            "used": [int(st[f"curve_used{i}"][idx].sum()) for i in range(len(bars))],
            "waste_bytes": [int(st[f"curve_waste{i}"][idx].sum()) for i in range(len(bars))],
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
    expert_bytes = STATE["expert_bytes"]
    fit = STATE["fit_slice"]
    judge = STATE["judge_slice"]
    arrays = STATE["inputs"][d]
    a_fit = select_rows(arrays["a"], fit)
    b_fit = select_rows(arrays["b"], fit)
    c_fit = select_rows(arrays["c"], fit)
    real_fit = select_rows(STATE["real"], fit)
    picks_fit = select_rows(STATE["picks"], fit)
    tier_fit = select_rows(STATE["tier"], fit)
    WT = STATE["wt"]
    if variant == "d":
        a_judge = select_rows(arrays["a"], judge)
        b_judge = select_rows(arrays["b"], judge)
        c_judge = select_rows(arrays["c"], judge)
        picks_judge = select_rows(STATE["picks"], judge)
        tier_judge = select_rows(STATE["tier"], judge)
        logits_a_fit = a_fit @ WT
        logits_b_fit = b_fit @ WT
        logits_c_fit = c_fit @ WT
        logits_a_judge = a_judge @ WT
        logits_b_judge = b_judge @ WT
        logits_c_judge = c_judge @ WT
        Y = real_fit - logits_c_fit
        lam, B, oof = fit_ridge(c_fit, Y, STATE["folds"])
        corrected_fit = logits_c_fit + oof
        kept = wins(logits_c_fit, corrected_fit, picks_fit, tier_fit, k, STATE["folds"])
        B_use = B if kept else None
        if kept:
            judge_d = logits_c_judge + c_judge @ B
            fit_d = logits_c_fit + c_fit @ B
            rank16 = truncate(B, 16)
            rank64 = truncate(B, 64)
            judge_f16 = logits_c_judge + c_judge @ rank16
            judge_f64 = logits_c_judge + c_judge @ rank64
            fit_f16 = logits_c_fit + c_fit @ rank16
            fit_f64 = logits_c_fit + c_fit @ rank64
        else:
            judge_d = logits_c_judge
            fit_d = logits_c_fit
            judge_f16 = logits_c_judge
            judge_f64 = logits_c_judge
            fit_f16 = logits_c_fit
            fit_f64 = logits_c_fit
        candidates = [
            ("a", logits_a_fit, logits_a_judge),
            ("b", logits_b_fit, logits_b_judge),
            ("c", logits_c_fit, logits_c_judge),
            ("d", fit_d, judge_d),
            ("f16", fit_f16, judge_f16),
            ("f64", fit_f64, judge_f64),
        ]
        metrics = {}
        for name, fl, jl in candidates:
            bars = select_bars(fl, picks_fit, tier_fit, k)
            metrics[name] = group_metrics(jl, picks_judge, tier_judge, k, widths, bars, expert_bytes)
        return {
            "layer": layer,
            "d": d,
            "variant": "d",
            "kept": kept,
            "lambda": float(lam),
            "metrics": metrics,
        }
    else:
        picks_fit = select_rows(STATE["picks"], fit)
        tier_fit = select_rows(STATE["tier"], fit)
        logits_b_fit = b_fit @ WT
        Y = real_fit - logits_b_fit
        lam, B, oof = fit_ridge(b_fit, Y, STATE["folds"])
        corrected_fit = logits_b_fit + oof
        kept = wins(logits_b_fit, corrected_fit, picks_fit, tier_fit, k, STATE["folds"])
        b_judge = select_rows(arrays["b"], judge)
        logits_b_judge = b_judge @ WT
        picks_judge = select_rows(STATE["picks"], judge)
        tier_judge = select_rows(STATE["tier"], judge)
        if kept:
            judge_e = logits_b_judge + b_judge @ B
            fit_e = logits_b_fit + b_fit @ B
        else:
            judge_e = logits_b_judge
            fit_e = logits_b_fit
        bars = select_bars(fit_e, picks_fit, tier_fit, k)
        metrics = {"e": group_metrics(judge_e, picks_judge, tier_judge, k, widths, bars, expert_bytes)}
        return {
            "layer": layer,
            "d": d,
            "variant": "e",
            "kept": kept,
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
            fit_recordings.append((rec["name"], start, start + rows))
        else:
            judge_idx.append(idx)
            for split, lo, hi in (
                ("prompt", 0, prompt_rows),
                ("gen", prompt_rows, rows),
            ):
                key = f"{kind}-{split}"
                groups.setdefault(key, []).append(np.arange(start + lo, start + hi, dtype=np.int64))
    fit_idx = np.concatenate(fit_idx) if fit_idx else np.arange(0, dtype=np.int64)
    judge_idx = np.concatenate(judge_idx) if judge_idx else np.arange(0, dtype=np.int64)
    if len(fit_idx) and not (
        fit_idx[-1] - fit_idx[0] + 1 == len(fit_idx)
        and np.all(np.diff(fit_idx) == 1)
    ):
        raise ValueError("the fitting recordings must be contiguous in the export")
    # Rows are in file order; use contiguous slices when the recordings are
    # ordered fit first, otherwise copy the rows.
    def index_for(idx):
        return idx if len(idx) else slice(0, 0)

    fit_sel = index_for(fit_idx)
    judge_sel = index_for(judge_idx)
    # Local indices of group rows inside the judge selection.
    judge_pos = np.full(total, -1, dtype=np.int64)
    judge_pos[judge_idx] = np.arange(len(judge_idx), dtype=np.int64)
    group_list = []
    for key in sorted(groups):
        idx = np.concatenate(groups[key])
        group_list.append((key, judge_pos[idx]))
    folds = []
    fit_base = int(fit_idx[0]) if len(fit_idx) else 0
    for _, start, end in fit_recordings:
        folds.append((start - fit_base, end - fit_base))
    return {
        "meta": meta,
        "router": router,
        "wt": wt,
        "real": real,
        "picks": picks,
        "tier": tier,
        "inputs": inputs,
        "fit_sel": fit_sel,
        "judge_sel": judge_sel,
        "fit_idx": fit_idx,
        "judge_idx": judge_idx,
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
            "picks_fit": data["picks"][data["fit_sel"]],
            "tier_fit": data["tier"][data["fit_sel"]],
            "picks_judge": data["picks"][data["judge_sel"]],
            "tier_judge": data["tier"][data["judge_sel"]],
        }
    )
    # Workers index the exported arrays by the fit/judge slices. Make the
    # slice names uniform for select_rows().
    STATE["fit_slice"] = data["fit_idx"]
    STATE["judge_slice"] = data["judge_idx"]
    tasks = []
    for d in data["meta"]["distances"]:
        tasks.append((int(data["meta"]["layer"]), int(d), "d"))
        tasks.append((int(data["meta"]["layer"]), int(d), "e"))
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
    lam, B, oof = fit_ridge(X_fit, Y, folds)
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
    # Pure noise: no pair is kept.
    for seed in range(5):
        nrng = np.random.default_rng(100 + seed)
        Y_noise = nrng.standard_normal(Y.shape).astype(np.float32)
        _, Bn, oofn = fit_ridge(X_fit, Y_noise, folds)
        plain_fit = X_fit @ WT
        assert not wins(plain_fit, plain_fit + oofn, picks_fit, tier_fit, k, folds), (
            f"noise seed {seed} kept a pair"
        )
        del Bn
    print("self-test OK")


def main():
    args = sys.argv[1:]
    if "--self-test" in args:
        self_test()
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
