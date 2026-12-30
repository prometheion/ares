#!/usr/bin/env python3
"""Fit and judge stand-ins for routed experts that lie only on the drive.

The measurement for issue #94 (docs/dev/studies/stand-ins.md).  No engine code:
the script reads kept layer files (m, picks, router weights, tiers, the router
row, and decoded expert matrices) and judges only on the judging texts.

Layer directory:
  meta.json       geometry, texts (group, kind, rows, prompt_rows), layout
  m.f32           [rows, N] f32, what the router and the experts read
  picks.u32       [rows, K] u32, in rank order
  weights.f32     [rows, K] f32, the router's weights for those picks
  tier.u8         [rows, E] u8, 0 none, 1 RAM, 2 VRAM at the step's start
  router.f32      [E, N] f32, decoder rows of ffn_gate_inp
  experts_q6.f32  [E, 3*N*FF] f32, per expert gate[FF,N], up[FF,N], down[N,FF]
  experts_iq3.f32 [E, 3*N*FF] f32, the same from the IQ3_XXS file (yardstick)

Results are written to a scratch .npz (never committed): one array per group,
scenario and way, plus the fitted `left` values of every way and expert.
"""
import argparse
import json
import math
import os
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

F32 = np.float32
RANKS = (2, 4, 8, 16)
WAYS = (
    "lowrank2",
    "lowrank4",
    "lowrank8",
    "lowrank16",
    "hotrod",
    "table",
    "leftout-renorm",
    "leftout-drop",
)
LOWRANK = {f"lowrank{r}": r for r in RANKS}
# Order used when two ways have the same `left` in the combined rule.  The
# fallback is dropping, which beats renormalising at the same `left` of 1.
WAY_ORDER = (
    "lowrank16",
    "lowrank8",
    "lowrank4",
    "lowrank2",
    "hotrod",
    "table",
    "leftout-drop",
)
# The first rows of a text route on a cold tier; they are left out of both
# fitting and judging.
COLD_START_ROWS = 16
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)


# ---------------------------------------------------------------------------
# Small arithmetic pieces


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0), dtype=np.float64))).astype(F32)


def silu(x):
    x = x.astype(F32, copy=False)
    return x * sigmoid(x)


def quant_act(x):
    """The int8 activations of the decode kernels (`ares_quant::act::dequantized`)."""
    x = np.ascontiguousarray(x, dtype=F32)
    shape = x.shape
    assert shape[-1] % 32 == 0, "activation rows must be whole groups of 32"
    g = x.reshape(-1, 32)
    amax = np.max(np.abs(g), axis=1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(F32)
    safe = np.where(d > 0, d, np.float32(1.0))
    r = g / safe
    # Rust's f32::round rounds halves away from zero.
    q = np.trunc(r + np.copysign(np.float32(0.5), r)).astype(F32)
    q = np.where(d > 0, np.clip(q, -127.0, 127.0), np.float32(0.0))
    return (q * d).astype(F32).reshape(shape)


def quantize_vector(v):
    v = np.asarray(v, dtype=F32)
    amax = float(np.max(np.abs(v))) if v.size else 0.0
    if amax > 0.0:
        scale = np.float32(amax / 127.0)
        r = v / scale
        q = np.trunc(r + np.copysign(np.float32(0.5), r))
        q = np.clip(q, -127.0, 127.0).astype(np.int8)
    else:
        scale = np.float32(0.0)
        q = np.zeros(v.shape, dtype=np.int8)
    return q, scale


def dequant_vector(q, scale):
    return (q.astype(F32) * np.float32(scale)).astype(F32)


def quantize_table(params):
    c = np.asarray(params["c"], dtype=F32)
    a = np.asarray(params["A"], dtype=F32)
    u = np.asarray(params["U"], dtype=F32)
    cq, cs = quantize_vector(c)
    aq = np.empty(a.shape, dtype=np.int8)
    asc = np.empty(a.shape[1], dtype=F32)
    for j in range(a.shape[1]):
        aq[:, j], asc[j] = quantize_vector(a[:, j])
    uq = np.empty(u.shape, dtype=np.int8)
    usc = np.empty(u.shape[1], dtype=F32)
    for j in range(u.shape[1]):
        uq[:, j], usc[j] = quantize_vector(u[:, j])
    out = {
        "c": dequant_vector(cq, cs),
        "A": (aq.astype(F32) * asc[None, :]).astype(F32),
        "U": (uq.astype(F32) * usc[None, :]).astype(F32),
    }
    return out


def table_vector_bytes(rank, n):
    """Bytes of a rank table's vectors and scales: c, and r pairs of a and u."""
    return (1 + 2 * rank) * (n + 4)


# ---------------------------------------------------------------------------
# Reduced-rank ridge regression


def fit_reduced_rank(X, Y, w, ranks):
    """Ridge to c + W x, then the best rank by the singular values of the fitted outputs.

    In the overdetermined case (n > N) ridge strength is chosen by generalised
    cross-validation on the training rows over alpha = 1e-6..1e3 times the
    mean diagonal of XtX, kept small only when the fit is nearly exact (as on
    a made-up linear expert).  In the underdetermined case (n <= N, the usual
    one here) the strength is one mean diagonal: GCV under-smooths there and
    leave-one-text-out needs at least that much regularisation.  Returns the
    f32 tables for each requested rank.
    """
    X = np.asarray(X, dtype=F32)
    Y = np.asarray(Y, dtype=F32)
    w = np.asarray(w, dtype=F32)
    n, feat = X.shape
    if n == 0:
        return {"lambda": 0.0, "ranks": {}}
    S = float(w.sum())
    if S <= 0:
        return {"lambda": 0.0, "ranks": {}}
    xbar = (w[:, None] * X).sum(axis=0) / F32(S)
    ybar = (w[:, None] * Y).sum(axis=0) / F32(S)
    d = np.sqrt(w)[:, None]
    Xc = X - xbar
    Yc = Y - ybar
    Xs = (d * Xc).astype(F32, copy=False)
    Ys = (d * Yc).astype(F32, copy=False)
    rmax = max(ranks)
    ranks_out = {}

    if n > feat:
        # Primal path: Xs is tall, so the N x N feature Gram matrices are
        # cheaper than the n x n dual ones.
        M = (Xs.T @ Xs).astype(F32, copy=False)
        B = (Xs.T @ Ys).astype(F32, copy=False)
        evals, U = np.linalg.eigh(M)
        evals = np.maximum(evals, 0.0).astype(F32)
        U = U.astype(F32, copy=False)
        C = U.T @ B
        c_norm2 = np.einsum("ij,ij->i", C, C).astype(np.float64)
        ev64 = evals.astype(np.float64)
        positive = ev64 > max(ev64.max(), 1.0) * 1e-12 if ev64.size else np.zeros(0, bool)
        p_norm2 = np.zeros(feat, dtype=np.float64)
        p_norm2[positive] = c_norm2[positive] / ev64[positive]
        mean_diag = float(ev64.sum()) / feat if feat else 0.0
        ys_norm2 = float(np.einsum("ij,ij->", Ys, Ys).astype(np.float64))
        orth = max(ys_norm2 - float(p_norm2.sum()), 0.0)
        alpha = 1.0
        if mean_diag > 0:
            best_score = math.inf
            best_alpha = 1.0
            best_rel = 1.0
            total = ys_norm2
            for a in ALPHAS:
                lam = a * mean_diag
                if lam <= 0:
                    continue
                frac = ev64 / (ev64 + lam)
                denom = 1.0 - float(frac.sum()) / n
                if denom <= 1e-12:
                    continue
                rfac = lam / (ev64 + lam)
                sse = orth + float(np.dot(rfac * rfac, p_norm2))
                score = sse / (denom * denom)
                if score < best_score:
                    best_score = score
                    best_alpha = a
                    best_rel = math.sqrt(sse / max(total, 1e-30))
            if best_alpha < 1.0 and best_rel > 1e-4:
                alpha = 1.0
            else:
                alpha = best_alpha
        best_lam = alpha * mean_diag if mean_diag > 0 else 1e-6
        inv = np.zeros(feat, dtype=F32)
        inv[positive] = (1.0 / (ev64[positive] + best_lam)).astype(F32)
        dvec = np.zeros(feat, dtype=F32)
        dvec[positive] = (ev64[positive] / (ev64[positive] + best_lam) ** 2).astype(F32)
        FTF = C.T @ (dvec[:, None] * C)
        ev, V = np.linalg.eigh(FTF)
        order = np.argsort(ev)[::-1]
        V = V[:, order].astype(F32, copy=False)
        rmax_eff = min(rmax, V.shape[1])
        Vfull = np.zeros((feat, rmax), dtype=F32)
        Vfull[:, :rmax_eff] = V[:, :rmax_eff]
        for r in sorted(set(ranks)):
            Vr = Vfull[:, :r]
            Afac = U @ (inv[:, None] * (C @ Vr))
            c = ybar - (xbar @ Afac) @ Vr.T
            ranks_out[r] = {
                "c": c.astype(F32),
                "A": Afac.astype(F32),
                "U": Vr.astype(F32),
            }
        return {"lambda": best_lam, "ranks": ranks_out}

    K = (Xs @ Xs.T).astype(F32, copy=False)
    evals, Q = np.linalg.eigh(K)
    evals = np.maximum(evals, 0.0).astype(F32)
    Q = Q.astype(F32, copy=False)
    P = Q.T @ Ys
    p_norm2 = np.einsum("ij,ij->i", P, P).astype(np.float64)
    mean_diag = float(evals.astype(np.float64).sum()) / feat if feat else 0.0
    ev64 = evals.astype(np.float64)
    alpha = 1.0
    best_lam = alpha * mean_diag if mean_diag > 0 else 1e-6

    inv = (1.0 / (evals + F32(best_lam))).astype(F32)
    A = Q @ (P * inv[:, None])
    K_A = Q @ ((evals * inv)[:, None] * P)
    # The centred fitted outputs; the constant stays a plain vector, as in the
    # table y = c + sum_r (a_r . x) u_r.
    F = (K_A / d.astype(F32)).astype(F32, copy=False)
    # SVD of the fitted outputs through its n x n Gram matrix.
    G = (F @ F.T).astype(F32, copy=False)
    ev, U = np.linalg.eigh(G)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    U = U[:, order].astype(F32, copy=False)
    Vfull = np.zeros((feat, rmax), dtype=F32)
    s0 = math.sqrt(max(float(ev[0]), 0.0)) if ev.size and ev[0] > 0 else 0.0
    for j in range(min(rmax, ev.size)):
        sj = math.sqrt(max(float(ev[j]), 0.0))
        if s0 > 0 and sj > 1e-12 * s0:
            Vfull[:, j] = ((F.T @ U[:, j]) / F32(sj)).astype(F32, copy=False)
    for r in sorted(set(ranks)):
        V = Vfull[:, :r]
        Afac = Xs.T @ (A @ V)
        c = ybar - (xbar @ Afac) @ V.T
        ranks_out[r] = {
            "c": c.astype(F32),
            "A": Afac.astype(F32),
            "U": V.astype(F32),
        }
    return {"lambda": best_lam, "ranks": ranks_out}


def predict_table(params, X):
    X = np.asarray(X, dtype=F32)
    return (params["c"][None, :] + (X @ params["A"]) @ params["U"].T).astype(F32)


def row_relative_errors(y_true, y_pred):
    yt = np.asarray(y_true, dtype=F32)
    yp = np.asarray(y_pred, dtype=F32)
    num = np.sum((yt - yp) ** 2, axis=1, dtype=np.float64)
    den = np.sum(yt.astype(np.float64) ** 2, axis=1)
    return np.where(den > 0, num / den, 0.0)


# ---------------------------------------------------------------------------
# Expert outputs from decoded weights


def expert_output(mm, dims, expert, X, quantized=False):
    """down @ (silu(gate @ m) * (up @ m)) for one expert, rows of X."""
    N, FF, E = dims["n_embd"], dims["ff"], dims["experts"]
    stride = 3 * N * FF
    base = expert * stride
    gate_up = np.asarray(mm[base : base + 2 * FF * N], dtype=F32).reshape(2 * FF, N)
    down = np.asarray(mm[base + 2 * FF * N : base + 3 * FF * N], dtype=F32).reshape(N, FF)
    X = np.ascontiguousarray(X, dtype=F32)
    if quantized:
        Xq = quant_act(X)
        gu = Xq @ gate_up.T
        g = gu[:, :FF]
        u = gu[:, FF:]
        act = silu(g) * u
        actq = quant_act(act)
        return (actq @ down.T).astype(F32)
    gu = X @ gate_up.T
    g = gu[:, :FF]
    u = gu[:, FF:]
    act = silu(g) * u
    return (act @ down.T).astype(F32)


def compute_picked_outputs(m, picks, dims, mm, quantized=False):
    """Exact (or engine-rounded) expert outputs for every row's picks.

    Returned shape is [K, rows, N] so that one rank slot is contiguous.
    """
    K = picks.shape[1]
    N = dims["n_embd"]
    out = np.zeros((K, picks.shape[0], N), dtype=F32)
    for e in range(dims["experts"]):
        rs, ks = np.nonzero(picks == e)
        if rs.size == 0:
            continue
        y = expert_output(mm, dims, e, m[rs], quantized=quantized)
        out[ks, rs, :] = y
    return out


# ---------------------------------------------------------------------------
# Routing logits and HotRod's candidate


def router_logits(m, router):
    """m is [rows, N], router is [E, N]; returns [rows, E]."""
    m = np.asarray(m, dtype=F32)
    router = np.asarray(router, dtype=F32)
    out = np.empty((m.shape[0], router.shape[0]), dtype=F32)
    for at in range(0, m.shape[0], 1024):
        sl = slice(at, min(at + 1024, m.shape[0]))
        out[sl] = m[sl] @ router.T
    return out


def hotrod_candidate(logits, picks, tier):
    """The highest-logit expert a tier holds that the row did not pick, -1 if none."""
    rows, E = logits.shape
    picked = np.zeros((rows, E), dtype=bool)
    picked[np.arange(rows)[:, None], picks] = True
    eligible = (tier != 0) & ~picked
    score = np.where(eligible, logits, -np.inf)
    best = np.argmax(score, axis=1).astype(np.int32)
    has = eligible.any(axis=1)
    best[~has] = -1
    return best


def hotrod_candidates(logits, picks, tier):
    """HotRod's stand-ins for each pick of a row in rank order.

    The j-th pick gets the highest-logit expert a tier holds that the row did
    not pick and that no earlier pick took; -1 where none is left.
    """
    rows, E = logits.shape
    K = picks.shape[1]
    out = np.full((rows, K), -1, dtype=np.int32)
    resident = tier != 0
    for r in range(rows):
        used = np.zeros(E, dtype=bool)
        used[picks[r].astype(np.int64)] = True
        order = np.argsort(-np.where(resident[r], logits[r], -np.inf), kind="stable")
        ptr = 0
        for k in range(K):
            while ptr < E and (not resident[r, order[ptr]] or used[order[ptr]]):
                ptr += 1
            if ptr >= E:
                break
            c = int(order[ptr])
            out[r, k] = c
            used[c] = True
            ptr += 1
    return out


# ---------------------------------------------------------------------------
# Closeness table and fallback selection


def top4_from_pair_sums(pair_sum, counts):
    """For each expert x, its four best stand-ins by mean relative error."""
    E = pair_sum.shape[0]
    mean = np.full((E, E), np.inf, dtype=np.float64)
    ok = counts > 0
    if np.any(ok):
        mean[ok] = pair_sum[ok] / counts[ok, None]
    np.fill_diagonal(mean, np.inf)
    out = []
    for x in range(E):
        if not ok[x]:
            out.append([])
            continue
        order = np.argsort(mean[x], kind="stable")
        picks = [(int(y), float(mean[x, y])) for y in order[:4] if y != x]
        out.append(picks)
    return out


def pick_present(row_picks, y):
    for v in row_picks:
        if int(v) == y:
            return True
    return False


def choose_cheapest_way(lefts, available, order=WAY_ORDER):
    """The way with the smallest left among those available; fixed tie order."""
    best = None
    best_left = math.inf
    for way in order:
        if not available.get(way, False):
            continue
        left = lefts.get(way, math.inf)
        if left < best_left:
            best_left = left
            best = way
    return best, best_left


# ---------------------------------------------------------------------------
# Analysis of one kept layer


def load_meta(layer_dir):
    with open(os.path.join(layer_dir, "meta.json")) as f:
        meta = json.load(f)
    return meta


def group_ranges(meta):
    out = {"fit": [], "judge": []}
    for t in meta["texts"]:
        out[t["group"]].append((t["start"], t["start"] + t["rows"], t["prompt_rows"], t["name"]))
    return out


def analyze_layer(layer_dir, verbose=True):
    meta = load_meta(layer_dir)
    dims = {
        "n_embd": int(meta["n_embd"]),
        "ff": int(meta["ff"]),
        "experts": int(meta["experts"]),
        "used": int(meta["used"]),
        "layer": int(meta["layer"]),
    }
    N, FF, E, K = dims["n_embd"], dims["ff"], dims["experts"], dims["used"]
    rows_total = int(meta["rows"])
    m = np.fromfile(os.path.join(layer_dir, "m.f32"), dtype="<f4").reshape(rows_total, N)
    picks = np.fromfile(os.path.join(layer_dir, "picks.u32"), dtype="<u4").reshape(rows_total, K)
    weights = np.fromfile(os.path.join(layer_dir, "weights.f32"), dtype="<f4").reshape(
        rows_total, K
    )
    tier = np.fromfile(os.path.join(layer_dir, "tier.u8"), dtype="u1").reshape(rows_total, E)
    router = np.fromfile(os.path.join(layer_dir, "router.f32"), dtype="<f4").reshape(E, N)
    q6_path = os.path.join(layer_dir, "experts_q6.f32")
    q6 = np.memmap(q6_path, dtype="<f4", mode="r")
    expected = E * 3 * N * FF
    if q6.size != expected:
        raise ValueError(f"{q6_path}: {q6.size} values, expected {expected}")
    iq3_path = os.path.join(layer_dir, "experts_iq3.f32")
    iq3 = None
    if os.path.exists(iq3_path):
        iq3 = np.memmap(iq3_path, dtype="<f4", mode="r")
        if iq3.size != expected:
            raise ValueError(f"{iq3_path}: {iq3.size} values, expected {expected}")

    ranges = group_ranges(meta)
    fit_indices = np.concatenate(
        [np.arange(a + COLD_START_ROWS, b) for a, b, _, _ in ranges["fit"] if b - a > COLD_START_ROWS]
    )
    judge_indices = np.concatenate(
        [np.arange(a + COLD_START_ROWS, b) for a, b, _, _ in ranges["judge"] if b - a > COLD_START_ROWS]
    )
    Rf, Rj = fit_indices.size, judge_indices.size
    R = rows_total
    fit_text_of_row = np.zeros(R, dtype=np.int32)
    judge_gen = np.zeros(Rj, dtype=bool)
    for ti, (a, b, prompt_rows, _) in enumerate(ranges["fit"]):
        for r in range(a, b):
            fit_text_of_row[r] = ti
    fit_text = fit_text_of_row[fit_indices].copy()
    for r, gi in enumerate(judge_indices):
        for ti, (a, b, prompt_rows, _) in enumerate(ranges["judge"]):
            if a <= gi < b:
                judge_gen[r] = (gi - a) >= prompt_rows
                break

    m_fit = np.ascontiguousarray(m[fit_indices])
    m_judge = np.ascontiguousarray(m[judge_indices])
    picks_fit = np.ascontiguousarray(picks[fit_indices])
    picks_judge = np.ascontiguousarray(picks[judge_indices])
    weights_fit = np.ascontiguousarray(weights[fit_indices])
    weights_judge = np.ascontiguousarray(weights[judge_indices])
    tier_fit = np.ascontiguousarray(tier[fit_indices])
    tier_judge = np.ascontiguousarray(tier[judge_indices])
    del m, picks, weights, tier

    logits_fit = router_logits(m_fit, router)
    logits_judge = router_logits(m_judge, router)
    # How many rows have a different top-K set than the recorded picks.
    top = np.argsort(-logits_fit, axis=1, kind="stable")[:, :K]
    want = np.sort(picks_fit.astype(np.int64), axis=1)
    got = np.sort(top.astype(np.int64), axis=1)
    mismatch_fit = int(np.any(want != got, axis=1).sum())
    topj = np.argsort(-logits_judge, axis=1, kind="stable")[:, :K]
    mismatch_judge = int(
        np.any(
            np.sort(picks_judge.astype(np.int64), axis=1)
            != np.sort(topj.astype(np.int64), axis=1),
            axis=1,
        ).sum()
    )

    if verbose:
        print(
            f"layer {dims['layer']}: fit rows {Rf}, judge rows {Rj} "
            f"(prompt {int((~judge_gen).sum())}, generated {int(judge_gen.sum())}), "
            f"logit/pick row mismatches fit {mismatch_fit}/{Rf}, judge {mismatch_judge}/{Rj}",
            flush=True,
        )

    # Exact outputs for the picks.
    Y_fit = compute_picked_outputs(m_fit, picks_fit, dims, q6)  # [K,Rf,N]
    Y_judge = compute_picked_outputs(m_judge, picks_judge, dims, q6)  # [K,Rj,N]
    pick_norm2_fit = np.sum(Y_fit.astype(np.float64) ** 2, axis=2)  # [K,Rf]

    # Rows that picked each expert, among fitting rows.
    pick_rows = [[] for _ in range(E)]
    for k in range(K):
        for r, e in enumerate(picks_fit[:, k]):
            pick_rows[int(e)].append(r)
    pick_rows = [np.asarray(v, dtype=np.int64) for v in pick_rows]
    counts_all = np.asarray([len(v) for v in pick_rows], dtype=np.int64)

    order_by_logit = np.argsort(-logits_fit, axis=0, kind="stable")
    hot_cands_fit = hotrod_candidates(logits_fit, picks_fit, tier_fit)

    ranks = RANKS
    # Tables: [rank][expert] -> params (f32 stored dequantised for int8)
    tables_i8 = {r: [None] * E for r in ranks}
    tables_f32 = {r: [None] * E for r in ranks}
    left_lr_f32 = {r: np.full(E, np.inf, dtype=np.float64) for r in ranks}
    left_lr_i8 = {r: np.full(E, np.inf, dtype=np.float64) for r in ranks}
    left_lr_count = np.zeros(E, dtype=np.int64)
    fit_n = np.zeros(E, dtype=np.int64)
    fit_extra = np.zeros(E, dtype=np.int64)

    row_err = np.empty((K, Rf, E), dtype=F32)
    hotrod_sum = np.zeros(E, dtype=np.float64)
    hotrod_count = np.zeros(E, dtype=np.int64)

    def select_rows(c, allowed, picked):
        """Picked rows of c in allowed, plus nearest rows to 64 when fewer."""
        picked = picked[allowed[picked]]
        need = 64 - picked.size
        extras = []
        if need > 0:
            for r in order_by_logit[:, c]:
                r = int(r)
                if not allowed[r] or pick_present(picks_fit[r], c):
                    continue
                extras.append(r)
                if len(extras) == need:
                    break
        rows = np.concatenate([picked, np.asarray(extras, dtype=np.int64)])
        w = np.concatenate(
            [np.ones(picked.size, dtype=np.float64), np.full(len(extras), 0.3, dtype=np.float64)]
        )
        return rows, w, len(extras)

    all_allowed = np.ones(Rf, dtype=bool)
    text_fit_count = np.bincount(fit_text, minlength=len(ranges["fit"]))
    if verbose:
        print("  fitting experts (closeness and low-rank tables)...", flush=True)
    for c in range(E):
        # Output of candidate c on every fitting row.
        Yc = expert_output(q6, dims, c, m_fit)
        # Relative errors of every pick against candidate c.
        yc_norm2 = np.sum(Yc.astype(np.float64) ** 2, axis=1)
        for k in range(K):
            dot = np.einsum("ij,ij->i", Y_fit[k], Yc)
            diff2 = pick_norm2_fit[k] + yc_norm2 - 2.0 * dot
            rel = np.where(
                pick_norm2_fit[k] > 0, np.maximum(diff2, 0.0) / pick_norm2_fit[k], 0.0
            )
            row_err[k, :, c] = rel.astype(F32)
            del dot, diff2, rel
        # Low-rank tables of expert c.
        picked = pick_rows[c]
        rows_final, w_final, extra_final = select_rows(c, all_allowed, picked)
        fit_n[c] = picked.size
        fit_extra[c] = extra_final
        if rows_final.size:
            fit_final = fit_reduced_rank(
                m_fit[rows_final], Yc[rows_final], w_final, ranks
            )
            for r in ranks:
                tables_f32[r][c] = fit_final["ranks"][r]
                tables_i8[r][c] = quantize_table(fit_final["ranks"][r])
            # Leave-one-text-out predictions.
            texts_n = len(ranges["fit"])
            sum_f32 = {r: 0.0 for r in ranks}
            sum_i8 = {r: 0.0 for r in ranks}
            cnt_total = 0
            for t in range(texts_n):
                held = picked[fit_text[picked] == t]
                if held.size == 0:
                    continue
                allowed = fit_text != t
                rows_tr, w_tr, _ = select_rows(c, allowed, picked)
                if rows_tr.size == 0:
                    continue
                fit_t = fit_reduced_rank(
                    m_fit[rows_tr], Yc[rows_tr], w_tr, ranks
                )
                Xh = m_fit[held]
                Yh = Yc[held]
                for r in ranks:
                    p32 = predict_table(fit_t["ranks"][r], Xh)
                    sum_f32[r] += float(row_relative_errors(Yh, p32).sum())
                    pi8 = predict_table(quantize_table(fit_t["ranks"][r]), Xh)
                    sum_i8[r] += float(row_relative_errors(Yh, pi8).sum())
                    del p32, pi8
                cnt_total += held.size
                del rows_tr, w_tr, fit_t, Xh, Yh, held
            left_lr_count[c] = cnt_total
            if cnt_total > 0:
                for r in ranks:
                    left_lr_f32[r][c] = sum_f32[r] / cnt_total
                    left_lr_i8[r][c] = sum_i8[r] / cnt_total
        del Yc, picked, rows_final
        if verbose and (c + 1) % 32 == 0:
            print(f"    candidate {c + 1}/{E}", flush=True)

    for k in range(K):
        cand_k = hot_cands_fit[:, k]
        ok = cand_k >= 0
        rows_ok = np.flatnonzero(ok)
        vals = np.asarray(row_err[k, rows_ok, cand_k[ok]], dtype=np.float64)
        x = picks_fit[rows_ok, k].astype(np.int64)
        hotrod_sum += np.bincount(x, weights=vals, minlength=E)
        hotrod_count += np.bincount(x, minlength=E)
    left_hotrod = np.where(hotrod_count > 0, hotrod_sum / np.maximum(hotrod_count, 1), np.inf)

    # Pair sums per fitting text: err_sum[t][x,y] and counts[t][x].
    texts_n = len(ranges["fit"])
    pair_sum = np.zeros((texts_n, E, E), dtype=np.float64)
    counts_text = np.zeros((texts_n, E), dtype=np.float64)
    for t in range(texts_n):
        rows_t = np.flatnonzero(fit_text == t)
        if rows_t.size == 0:
            continue
        for k in range(K):
            pk = picks_fit[rows_t, k].astype(np.int64)
            onehot = np.zeros((E, rows_t.size), dtype=np.float64)
            onehot[pk, np.arange(rows_t.size)] = 1.0
            pair_sum[t] += onehot @ row_err[k, rows_t, :].astype(np.float64)
            counts_text[t] += np.bincount(pk, minlength=E)
            del onehot, pk
        del rows_t

    # Closeness tables: final one on all fitting texts, and leave-one-text-out
    # selection for `left[table]`.
    all_sum = pair_sum.sum(axis=0)
    all_counts = counts_text.sum(axis=0)
    table_candidates = top4_from_pair_sums(all_sum, all_counts)
    table_sum = np.zeros(E, dtype=np.float64)
    table_count = np.zeros(E, dtype=np.int64)
    table_total = np.zeros(E, dtype=np.int64)
    for t in range(texts_n):
        train_sum = pair_sum.sum(axis=0) - pair_sum[t]
        train_counts = all_counts - counts_text[t]
        cand = top4_from_pair_sums(train_sum, train_counts)
        rows_t = np.flatnonzero(fit_text == t)
        for r in rows_t:
            rp = picks_fit[r].tolist()
            for k in range(K):
                x = int(picks_fit[r, k])
                table_total[x] += 1
                chosen = None
                for y, _ in cand[x]:
                    if tier_fit[r, y] != 0 and not pick_present(rp, y):
                        chosen = y
                        break
                if chosen is not None:
                    table_sum[x] += float(row_err[k, r, chosen])
                    table_count[x] += 1
        del train_sum, train_counts, cand
    left_table = np.where(table_count > 0, table_sum / np.maximum(table_count, 1), np.inf)
    availability_table = np.where(
        table_total > 0, table_count / np.maximum(table_total, 1), 0.0
    )
    left_leftout = np.ones(E, dtype=np.float64)
    left_by_way = {
        "hotrod": left_hotrod,
        "table": left_table,
        "leftout-renorm": left_leftout,
        "leftout-drop": left_leftout,
    }
    for r in ranks:
        left_by_way[f"lowrank{r}"] = left_lr_i8[r]

    # Judge outputs.
    judge_gen_idx = np.flatnonzero(judge_gen)
    judge_prompt_idx = np.flatnonzero(~judge_gen)
    missing = np.zeros((Rj, K), dtype=bool)
    tier_pick = np.empty((Rj, K), dtype=np.uint8)
    for r in range(Rj):
        tier_pick[r] = tier_judge[r, picks_judge[r]]
    missing = tier_pick == 0
    missing_any = missing.any(axis=1)
    missing_from3 = missing[:, 2:].any(axis=1) if K > 2 else np.zeros(Rj, dtype=bool)

    s = np.zeros((Rj, N), dtype=F32)
    for k in range(K):
        s += weights_judge[:, k, None] * Y_judge[k]
    s_norm = np.sqrt(np.sum(s.astype(np.float64) ** 2, axis=1))

    hotrod_j = hotrod_candidate(logits_judge, picks_judge, tier_judge)
    miss_row, miss_slot = np.nonzero(missing)
    M = miss_row.size
    miss_expert = picks_judge[miss_row, miss_slot].astype(np.int64)
    miss_weight = weights_judge[miss_row, miss_slot].astype(F32)
    miss_gen = judge_gen[miss_row]
    Y_miss = Y_judge[miss_slot, miss_row, :].copy()  # [M,N]
    wy_miss = (miss_weight[:, None] * Y_miss).astype(F32)  # [M,N]

    # Replacing candidates and availability for another-expert ways.
    hot_cand = hotrod_j[miss_row]
    hot_avail = hot_cand >= 0
    table_cand = np.full(M, -1, dtype=np.int32)
    for p in range(M):
        x = int(miss_expert[p])
        r = int(miss_row[p])
        rp = picks_judge[r].tolist()
        for y, _ in table_candidates[x]:
            if tier_judge[r, y] != 0 and not pick_present(rp, y):
                table_cand[p] = y
                break
    table_avail = table_cand >= 0
    lr_avail = {}
    for r in ranks:
        lr_avail[f"lowrank{r}"] = np.asarray(
            [tables_i8[r][int(x)] is not None for x in miss_expert], dtype=bool
        )

    def expert_output_for_pairs(cands, avail):
        """Outputs of the candidate expert for each missing pick."""
        out = np.zeros((M, N), dtype=F32)
        for e in range(E):
            sel = np.flatnonzero(avail & (cands == e))
            if sel.size == 0:
                continue
            rows = miss_row[sel]
            y = expert_output(q6, dims, e, m_judge[rows])
            out[sel] = y
        return out

    Y_hot = expert_output_for_pairs(hot_cand, hot_avail)
    Y_table = expert_output_for_pairs(table_cand, table_avail)
    Y_low = {}
    for r in ranks:
        arr = np.zeros((M, N), dtype=F32)
        avail = lr_avail[f"lowrank{r}"]
        for e in range(E):
            sel = np.flatnonzero(avail & (miss_expert == e))
            if sel.size == 0:
                continue
            par = tables_i8[r][e]
            arr[sel] = predict_table(par, m_judge[miss_row[sel]])
        Y_low[r] = arr

    repl_by_way = {
        "hotrod": (Y_hot, hot_avail),
        "table": (Y_table, table_avail),
    }
    for r in ranks:
        repl_by_way[f"lowrank{r}"] = (Y_low[r], lr_avail[f"lowrank{r}"])
    for way in ("leftout-renorm", "leftout-drop"):
        repl_by_way[way] = (None, np.ones(M, dtype=bool))

    resident_order = np.argsort(
        -np.where(tier_judge != 0, logits_judge, -np.inf), axis=1, kind="stable"
    )

    def hotrod_errors(selected):
        """Row errors when HotRod stands in for the selected missing picks.

        In rank order each selected pick gets the highest-logit resident
        expert the row does not pick and no earlier swap took (no candidate
        leaves the pick exact); all computed picks then take the softmax of
        their own logits.
        """
        errs = np.zeros(Rj, dtype=np.float64)
        sel = np.flatnonzero(selected)
        if sel.size == 0:
            return errs
        cand = np.full(M, -1, dtype=np.int32)
        by_row = {}
        for p in sel:
            by_row.setdefault(int(miss_row[p]), []).append(int(p))
        rows_a = np.fromiter(by_row.keys(), dtype=np.int64, count=len(by_row))
        row_to_idx = {int(r): i for i, r in enumerate(rows_a)}
        ids = picks_judge[rows_a].astype(np.int64).copy()
        lg = logits_judge[rows_a[:, None], ids]
        for i, r in enumerate(rows_a):
            used = np.zeros(E, dtype=bool)
            used[picks_judge[r].astype(np.int64)] = True
            order = resident_order[r]
            ptr = 0
            for p in by_row[int(r)]:
                k = int(miss_slot[p])
                while ptr < E and (tier_judge[r, order[ptr]] == 0 or used[order[ptr]]):
                    ptr += 1
                if ptr >= E:
                    break
                c = int(order[ptr])
                cand[p] = c
                used[c] = True
                ptr += 1
                ids[i, k] = c
                lg[i, k] = logits_judge[r, c]
        lg = lg.astype(np.float64)
        lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        w_new = (ex / ex.sum(axis=1, keepdims=True)).astype(F32)
        base = np.einsum("mk,kmn->mn", w_new, Y_judge[:, rows_a, :]).astype(F32)
        rep = np.flatnonzero(cand >= 0)
        if rep.size:
            Y_cand = expert_output_for_pairs(cand, cand >= 0)
            ri = np.asarray([row_to_idx[int(miss_row[p])] for p in rep], dtype=np.int64)
            ks = miss_slot[rep]
            diff = (Y_cand[rep] - Y_judge[ks, miss_row[rep], :]).astype(F32)
            corr = (w_new[ri, ks, None] * diff).astype(F32)
            np.add.at(base, ri, corr)
        delta = (base - s[rows_a]).astype(np.float64)
        errs[rows_a] = np.sqrt(np.sum(delta * delta, axis=1)) / np.maximum(s_norm[rows_a], 1e-30)
        return errs

    def norm_rel(diff):
        return np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=1)) / np.maximum(s_norm, 1e-30)

    def errors_single(way, p_idx):
        """Error of replacing exactly one missing pick per row, for picks p_idx."""
        if p_idx.size == 0:
            return np.zeros(0)
        rows = miss_row[p_idx]
        w = miss_weight[p_idx]
        if way == "leftout-renorm":
            wy = wy_miss[p_idx]
            sn = s[rows]
            factor = np.where(w < 1.0, 1.0 / np.maximum(1.0 - w, 1e-30), 0.0)
            diff = (factor[:, None] - 1.0) * sn - factor[:, None] * wy
            return np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=1)) / np.maximum(
                s_norm[rows], 1e-30
            )
        if way == "leftout-drop":
            wy = wy_miss[p_idx]
            return np.sqrt(np.sum(wy.astype(np.float64) ** 2, axis=1)) / np.maximum(
                s_norm[rows], 1e-30
            )
        yrepl, _ = repl_by_way[way]
        diff = (w[:, None] * (yrepl[p_idx] - Y_miss[p_idx])).astype(F32)
        return np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=1)) / np.maximum(
            s_norm[rows], 1e-30
        )

    def errors_rows(way, selected, renorm_flag=None, best_way=None):
        """Row errors [Rj] when `selected` picks are replaced."""
        sel = np.flatnonzero(selected)
        if sel.size == 0:
            return np.zeros(Rj, dtype=np.float64)
        rows = miss_row[sel]
        if way == "hotrod":
            return hotrod_errors(selected)
        if way == "combined":
            is_drop = np.asarray([best_way[p] == "leftout-drop" for p in sel], dtype=bool)
            delta = np.zeros((Rj, N), dtype=F32)
            add = sel[~is_drop]
            if add.size:
                rows_a = miss_row[add]
                ways_a = [best_way[p] for p in add]
                diff = np.zeros((add.size, N), dtype=F32)
                for wn in WAY_ORDER:
                    if wn == "leftout-drop":
                        continue
                    idx = np.asarray([i for i, z in enumerate(ways_a) if z == wn], dtype=np.int64)
                    if idx.size == 0:
                        continue
                    p = add[idx]
                    yrepl, _ = repl_by_way[wn]
                    diff[idx] = miss_weight[p, None] * (yrepl[p] - Y_miss[p])
                np.add.at(delta, rows_a, diff)
            drop_idx = sel[is_drop]
            ly = np.zeros((Rj, N), dtype=F32)
            if drop_idx.size:
                np.add.at(ly, miss_row[drop_idx], wy_miss[drop_idx])
            diff = delta - ly
            return np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=1)) / np.maximum(
                s_norm, 1e-30
            )
        if way in ("leftout-renorm", "leftout-drop"):
            lw = np.bincount(miss_row[sel], weights=miss_weight[sel], minlength=Rj)
            ly = np.zeros((Rj, N), dtype=F32)
            np.add.at(ly, miss_row[sel], wy_miss[sel])
            if way == "leftout-drop":
                diff = -ly
                return np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=1)) / np.maximum(
                    s_norm, 1e-30
                )
            factor = np.where(lw < 1.0, 1.0 / np.maximum(1.0 - lw, 1e-30), 0.0)
            s2 = factor[:, None] * (s - ly)
            diff = s2 - s
            return np.sqrt(np.sum(diff.astype(np.float64) ** 2, axis=1)) / np.maximum(
                s_norm, 1e-30
            )
        yrepl, _ = repl_by_way[way]
        diff_m = (miss_weight[sel, None] * (yrepl[sel] - Y_miss[sel])).astype(F32)
        delta = np.zeros((Rj, N), dtype=F32)
        np.add.at(delta, rows, diff_m)
        return np.sqrt(np.sum(delta.astype(np.float64) ** 2, axis=1)) / np.maximum(
            s_norm, 1e-30
        )

    results = {
        "layer": np.asarray([dims["layer"]]),
        "n_embd": np.asarray([N]),
        "ff": np.asarray([FF]),
        "experts": np.asarray([E]),
        "used": np.asarray([K]),
        "rows_fit": np.asarray([Rf]),
        "rows_judge": np.asarray([Rj]),
        "mismatch_fit": np.asarray([mismatch_fit]),
        "mismatch_judge": np.asarray([mismatch_judge]),
        "missing_total": np.asarray([M]),
        "missing_prompt": np.asarray([int((~miss_gen).sum())]),
        "missing_gen": np.asarray([int(miss_gen.sum())]),
        "fit_counts": counts_all,
        "fit_n": fit_n,
        "fit_extra": fit_extra,
        "table_availability": availability_table,
        "hotrod_availability": np.where(
            counts_all > 0, hotrod_count / np.maximum(counts_all, 1), 0.0
        ),
        "left_hotrod": left_hotrod,
        "left_table": left_table,
        "left_lowrank_count": left_lr_count,
    }
    for r in ranks:
        results[f"left_lr_f32_{r}"] = left_lr_f32[r]
        results[f"left_lr_i8_{r}"] = left_lr_i8[r]
    results["table_candidates"] = np.asarray(
        [
            [table_candidates[x][j][0] if j < len(table_candidates[x]) else -1 for j in range(4)]
            for x in range(E)
        ],
        dtype=np.int32,
    )
    results["table_candidate_left"] = np.asarray(
        [
            [table_candidates[x][j][1] if j < len(table_candidates[x]) else np.inf for j in range(4)]
            for x in range(E)
        ],
        dtype=np.float64,
    )

    # Helpers for grouping stored row errors.
    group_rows = {"prompt": judge_prompt_idx, "gen": judge_gen_idx}

    def split_store(prefix, err_by_row, row_mask):
        for gname, gidx in group_rows.items():
            sel = gidx[row_mask[gidx]]
            results[f"{prefix}_{gname}"] = err_by_row[sel].astype(np.float32)

    # Scenario a: one missing pick replaced, by rank.
    for way in WAYS:
        avail = repl_by_way[way][1]
        for k in range(K):
            p_idx = np.flatnonzero((miss_slot == k) & avail)
            errs = np.zeros(Rj, dtype=np.float64)
            row_mask = np.zeros(Rj, dtype=bool)
            if p_idx.size:
                rows = miss_row[p_idx]
                if way == "hotrod":
                    sel_mask = np.zeros(M, dtype=bool)
                    sel_mask[p_idx] = True
                    e = hotrod_errors(sel_mask)[rows]
                else:
                    e = errors_single(way, p_idx)
                # One pick per row for this rank.
                errs[rows] = e
                row_mask[rows] = True
            else:
                rows = np.zeros(0, dtype=np.int64)
            for gname, gidx in group_rows.items():
                sel = gidx[row_mask[gidx]]
                results[f"a_{way}_rank{k + 1}_{gname}"] = errs[sel].astype(np.float32)
                results[f"a_{way}_rank{k + 1}_{gname}_n"] = np.asarray([sel.size])

    # Scenario b and c.
    for way in WAYS:
        avail = repl_by_way[way][1]
        sel_all = avail
        errs_b = errors_rows(way, sel_all)
        split_store(f"b_{way}", errs_b, missing_any)
        sel_c = avail & (miss_slot >= 2)
        errs_c = errors_rows(way, sel_c)
        split_store(f"c_{way}", errs_c, missing_from3)
        for gname, gmask in (("prompt", ~miss_gen), ("gen", miss_gen)):
            n_g = int(gmask.sum())
            results[f"b_{way}_{gname}_avail"] = np.asarray(
                [float(avail[gmask].sum()) / max(n_g, 1)]
            )
            results[f"c_{way}_{gname}_avail"] = np.asarray(
                [float((avail & (miss_slot >= 2))[gmask].sum()) / max(n_g, 1)]
            )

    # Combined rule: cheapest available way for each missing pick.
    best_way = [None] * M
    best_left = np.full(M, np.inf)
    for way in WAY_ORDER:
        avail = repl_by_way[way][1]
        left = left_by_way[way]
        cost_left = left[miss_expert]
        better = avail & (cost_left < best_left)
        for p in np.flatnonzero(better):
            best_way[p] = way
            best_left[p] = cost_left[p]
    # leftout always available, so every pick has a way.
    results["combined_choice_counts"] = np.asarray(
        [sum(1 for w in best_way if w == name) for name in WAY_ORDER], dtype=np.int64
    )

    sel_all_comb = np.ones(M, dtype=bool)
    errs_b_comb = errors_rows("combined", sel_all_comb, best_way=best_way)
    split_store("b_combined", errs_b_comb, missing_any)
    sel_c_comb = miss_slot >= 2
    errs_c_comb = errors_rows("combined", sel_c_comb, best_way=best_way)
    split_store("c_combined", errs_c_comb, missing_from3)

    # Scenario d: cheapest picks first by w^2 * left.
    def fraction_errors(way, fraction):
        # Returns dict group -> (row errors over rows with missing, availability share)
        out = {}
        if way == "combined":
            costs = (miss_weight.astype(np.float64) ** 2) * best_left
            avail = np.ones(M, dtype=bool)
        else:
            left = left_by_way[way]
            costs = (miss_weight.astype(np.float64) ** 2) * left[miss_expert]
            avail = repl_by_way[way][1]
        for gname, gmask in (("prompt", ~miss_gen), ("gen", miss_gen)):
            group_picks = np.flatnonzero(gmask)
            if group_picks.size == 0:
                out[gname] = (np.zeros(0), 0.0)
                continue
            replaceable = group_picks[avail[group_picks]]
            target = int(math.floor(float(fraction) * group_picks.size + 0.5))
            if target <= 0 or replaceable.size == 0:
                sel = np.zeros(M, dtype=bool)
            else:
                order = replaceable[np.argsort(costs[replaceable], kind="stable")]
                take = order[: min(target, order.size)]
                sel = np.zeros(M, dtype=bool)
                sel[take] = True
            if way == "combined":
                err = errors_rows("combined", sel, best_way=best_way)
            else:
                err = errors_rows(way, sel)
            # The share of this group's missing picks this way could replace.
            row_mask = missing_any & (judge_gen == (gname == "gen"))
            out[gname] = (err[row_mask].astype(np.float32), replaceable.size / group_picks.size)
        return out

    for frac in (0.25, 0.5, 0.75, 1.0):
        for way in list(WAYS) + ["combined"]:
            vals = fraction_errors(way, frac)
            for gname, (arr, share) in vals.items():
                results[f"d_{way}_{int(round(frac * 100))}_{gname}"] = arr.astype(np.float32)
                results[f"d_{way}_{int(round(frac * 100))}_{gname}_avail"] = np.asarray([share])
    # A 1 % curve of the combined rule for the yardstick crossing.
    for pct in range(1, 100):
        vals = fraction_errors("combined", pct / 100.0)
        for gname, (arr, _) in vals.items():
            results[f"curve_combined_{pct}_{gname}"] = arr.astype(np.float32)

    # Yardstick 1: engine int8 activations against exact.
    Y_round = compute_picked_outputs(m_judge, picks_judge, dims, q6, quantized=True)
    s_round = np.zeros((Rj, N), dtype=F32)
    for k in range(K):
        s_round += weights_judge[:, k, None] * Y_round[k]
    err_round = np.sqrt(np.sum((s_round - s).astype(np.float64) ** 2, axis=1)) / np.maximum(
        s_norm, 1e-30
    )
    for gname, gidx in group_rows.items():
        results[f"yard_round_{gname}"] = err_round[gidx].astype(np.float32)
    del Y_round, s_round

    # Yardstick 2: experts of the IQ3_XXS file against Q6_K for the same m.
    if iq3 is not None:
        Y_iq = compute_picked_outputs(m_judge, picks_judge, dims, iq3)
        s_iq = np.zeros((Rj, N), dtype=F32)
        for k in range(K):
            s_iq += weights_judge[:, k, None] * Y_iq[k]
        err_iq = np.sqrt(np.sum((s_iq - s).astype(np.float64) ** 2, axis=1)) / np.maximum(
            s_norm, 1e-30
        )
        for gname, gidx in group_rows.items():
            results[f"yard_iq3_{gname}"] = err_iq[gidx].astype(np.float32)
        del Y_iq, s_iq
    else:
        for gname in group_rows:
            results[f"yard_iq3_{gname}"] = np.zeros(0, dtype=np.float32)

    if verbose:
        print(f"layer {dims['layer']}: done", flush=True)
    return results


# ---------------------------------------------------------------------------
# Self-test


def _write_tiny_layer(root):
    """A tiny made-up layer: expert 0 and expert 1 have identical weights."""
    rng = np.random.default_rng(7)
    N, FF, E, K = 32, 32, 3, 1
    texts = [
        {"name": "fit-a", "group": "fit", "kind": "prose", "rows": 40, "prompt_rows": 25},
        {"name": "fit-b", "group": "fit", "kind": "code", "rows": 40, "prompt_rows": 25},
        {"name": "judge-a", "group": "judge", "kind": "prose", "rows": 40, "prompt_rows": 25},
    ]
    start = 0
    for t in texts:
        t["start"] = start
        start += t["rows"]
    R = start
    m = rng.normal(0.0, 1.0, size=(R, N)).astype(F32)
    picks = np.zeros((R, K), dtype=np.uint32)
    weights = np.ones((R, K), dtype=F32)
    tier = np.zeros((R, E), dtype=np.uint8)
    tier[:, 0] = 0  # picked expert lies only on the drive
    tier[:, 1] = 2  # its equal twin is in VRAM
    router = rng.normal(0.0, 1.0, size=(E, N)).astype(F32)
    # Make expert 1 the highest logit among held experts on every row.
    router[1] = routers = np.zeros(N, dtype=F32)
    routers[:] = 0.0
    # Experts' decoded weights: 0 and 1 are identical.
    shape = (E, 3 * N * FF)
    W = rng.normal(0.0, 0.2, size=shape).astype(F32)
    W[1] = W[0]
    meta = {
        "layer": 2,
        "n_embd": N,
        "ff": FF,
        "experts": E,
        "used": K,
        "rows": R,
        "texts": texts,
        "experts_layout": "gate[ff,n] up[ff,n] down[n,ff]",
    }
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta, f)
    m.tofile(os.path.join(root, "m.f32"))
    picks.tofile(os.path.join(root, "picks.u32"))
    weights.tofile(os.path.join(root, "weights.f32"))
    tier.tofile(os.path.join(root, "tier.u8"))
    router.tofile(os.path.join(root, "router.f32"))
    W.tofile(os.path.join(root, "experts_q6.f32"))
    W.tofile(os.path.join(root, "experts_iq3.f32"))


def self_test():
    rng = np.random.default_rng(11)
    # 1. An expert that is linear is found exactly at its rank.
    N, n = 16, 80
    r_true = 3
    X = rng.normal(size=(n, N)).astype(F32)
    A = rng.normal(size=(N, r_true))
    U = rng.normal(size=(N, r_true))
    c = rng.normal(size=N)
    Y = (c[None, :] + (X.astype(np.float64) @ A) @ U.T).astype(F32)
    fit = fit_reduced_rank(X, Y, np.ones(n), (2, 3, 8))
    e3 = row_relative_errors(Y, predict_table(fit["ranks"][3], X))
    e2 = row_relative_errors(Y, predict_table(fit["ranks"][2], X))
    assert float(e3.max()) < 1e-6, f"rank 3 linear fit not exact: {float(e3.max())}"
    assert float(e2.mean()) > 1e-4, f"rank 2 fit should miss the linear expert: {float(e2.mean())}"
    # Plain f32 and int8 sizes.
    assert table_vector_bytes(4, 2048) == 9 * 2052
    q = quantize_table(fit["ranks"][3])
    assert set(q) == {"c", "A", "U"}
    assert np.allclose(q["c"].shape, (N,))

    # 2. Two equal experts stand in for each other with error 0.
    with tempfile.TemporaryDirectory(prefix="standin-selftest-") as tmp:
        _write_tiny_layer(tmp)
        res = analyze_layer(tmp, verbose=False)
        # HotRod's stand-in (expert 1) and the closeness table (expert 1)
        # have error 0 when replacing or dropping in expert 0.
        # Identical outputs differ only by float32 dot-product rounding (squared
        # relative error below 1e-6).
        assert float(np.max(res["a_hotrod_rank1_prompt"])) < 1e-5
        assert float(np.max(res["a_table_rank1_prompt"])) < 1e-5
        assert float(np.max(res["b_hotrod_gen"])) < 1e-5
        assert float(np.max(res["b_table_gen"])) < 1e-5
        assert float(res["left_hotrod"][0]) < 1e-6
        assert float(res["left_table"][0]) < 1e-6
        assert int(res["table_candidates"][0, 0]) == 1
        # The first COLD_START_ROWS rows of the judging text are left out.
        assert int(res["rows_judge"][0]) == 40 - COLD_START_ROWS
        assert "leftout-drop" in WAY_ORDER and "leftout-renorm" not in WAY_ORDER

    # 2b. HotRod gives distinct resident candidates in rank order.
    logits = np.asarray([[5.0, 4.0, 9.0, 8.0]], dtype=F32)
    picks = np.asarray([[0, 1]], dtype=np.uint32)
    tier = np.asarray([[0, 0, 2, 2]], dtype=np.uint8)
    cands = hotrod_candidates(logits, picks, tier)
    assert cands.tolist() == [[2, 3]], cands

    # 3. The cheapest of all ways is never worse than one alone on fitting rows.
    # One missing pick of weight 1 per fitting row; each way misses by a
    # constant relative L; the cheapest of all ways takes the lowest L.
    fit_y = rng.normal(size=(10, N)).astype(F32)
    fit_y /= np.sqrt(np.sum(fit_y.astype(np.float64) ** 2, axis=1, keepdims=True))
    lefts = {"A": 0.04, "B": 0.01, "C": 0.09}
    way_err = {name: math.sqrt(left) for name, left in lefts.items()}
    best, best_left = choose_cheapest_way(
        lefts, {k: True for k in lefts}, order=("A", "B", "C")
    )
    assert best == "B" and best_left == 0.01
    for name, err in way_err.items():
        assert math.sqrt(best_left) <= err + 1e-12
    replacements = {}
    for name, err in way_err.items():
        replacements[name] = (fit_y - err * fit_y).astype(F32)
    for name in lefts:
        got = float(row_relative_errors(fit_y, replacements[name]).max())
        assert abs(got - lefts[name]) < 1e-5
        got_best = float(row_relative_errors(fit_y, replacements[best]).max())
        assert got_best <= got + 1e-7
    print("self-test OK")


# ---------------------------------------------------------------------------
# Command line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--layer", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.layer or not args.out:
        ap.error("--layer DIR and --out FILE.npz are needed")
    res = analyze_layer(args.layer, verbose=not args.quiet)
    np.savez_compressed(args.out, **res)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
