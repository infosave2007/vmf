#!/usr/bin/env python3
"""Exact minima: LCDM, r=1, free r for delta0 in D0 and five data combinations.

Surrogate minimum, then Gauss-Newton on exact residuals. usage: fit.py [workers]
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

import h1lib as H
import surrogate as S
from run_grid import D0, TMIN

HERE = Path(__file__).resolve().parent
SZ = SUR = None


def init():
    global SZ, SUR
    SZ, SUR = H.setup(), {}


def sur(d):
    if d not in SUR:
        SUR[d] = S.Sur(d, SZ)
    return SUR[d]


def clip_step(p, step, lo):
    """Keep c, r non-negative and c below the surrogate edge."""
    return np.maximum(p + step, lo)


def refine(q, c, r, d, m, model, combo):
    """Gauss-Newton with exact residual and surrogate Jacobian. Dark columns: exact finite differences of the surrogate."""
    lc = model == "lcdm"
    hist, best = [], None
    s = None if lc else sur(d)
    for it in range(7):
        v, der = H.exact(q, c, r, d, lcdm=lc)
        chi = float(v[m] @ v[m])
        hist.append(chi)
        if best is None or chi < best[0] - 1e-9:
            best = (chi, q.copy(), c, r, v, der)
        if lc:
            J = S.jac_at(0, 0, 0, SZ, S.data_part(SZ), True)[:SZ.sum()]
            dark = []
        else:
            t = c / s.cm(r)
            J = s.jac(t, r)[:SZ.sum()]
            e = 1e-3
            col_c = (s.vec(t + e, r) - s.vec(t - e, r))[:SZ.sum()] / (2 * e) / s.cm(r)
            dark = [col_c]
            if model == "free":
                f = lambda rr: s.vec(c / s.cm(rr), rr)[:SZ.sum()]  # noqa: E731
                lo = max(r - e, 0)
                dark.append((f(r + e) - f(lo)) / (r + e - lo))
        A = np.column_stack([J, *dark])[m]
        F = A.T @ A
        g = A.T @ v[m]
        step = -np.linalg.solve(F, g)
        gain = float(-(2 * g @ step + step @ F @ step))
        if gain < 0.02:
            break
        if len(hist) > 1 and chi > best[0]:
            # overshoot: return to half way
            q, c, r = 0.5 * (q + best[1]), 0.5 * (c + best[2]), 0.5 * (r + best[3])
            continue
        q = q + step[:7]
        if not lc:
            c = float(np.clip(c + np.clip(step[7], -0.3, 0.3), 1e-3, None))
            if model == "free":
                r = float(np.clip(r + np.clip(step[8], -0.3, 0.3), 0, 1.5))
    return best, hist, gain, np.sqrt(np.diag(np.linalg.inv(F)))


def job(a):
    model, d, combo = a
    t0 = time.time()
    m = H.mask(combo, SZ)
    if model == "lcdm":
        q, c, r, prof = H.CEN.copy(), 0.0, 0.0, None
    else:
        s = sur(d)
        f = lambda t, r: s.best_q(t, r, m)[0]  # noqa: E731
        ts = np.linspace(TMIN, 1, 41)
        rs = [1.0] if model == "r1" else np.linspace(0, 1.5, 31)
        grid = np.array([[f(t, r) for r in rs] for t in ts])
        i, j = np.unravel_index(np.nanargmin(grid), grid.shape)
        if model == "r1":
            t = minimize_scalar(lambda t: f(t, 1.0), bounds=(ts[max(i - 1, 0)], ts[min(i + 1, 40)]), method="bounded", options={"xatol": 1e-5}).x
            r = 1.0
        else:
            o = minimize(lambda u: f(np.clip(u[0], TMIN, 1), np.clip(u[1], 0, 1.5)), [ts[i], rs[j]], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4})
            t, r = float(np.clip(o.x[0], TMIN, 1)), float(np.clip(o.x[1], 0, 1.5))
        chis, dq, _, _ = s.best_q(t, r, m)
        q, c = H.CEN + dq, t * s.cm(r)
        prof = chis
    best, hist, gain, err = refine(q, c, r, d, m, model, combo)
    chi, q, c, r, v, der = best
    out = {"model": model, "delta0": d, "data": combo, "chi2": chi, "chi2_parts": H.parts(v, combo, SZ), "surrogate_chi2_at_start": prof,
           "exact_history": hist, "last_predicted_gain": gain, **{n: float(x) for n, x in zip(H.mc.NAMES[:7], q)}, "c_de": c, "r": r,
           "h": der[0], "Omega_m": der[1], "sigma8": der[2], "x_s_over_x0": der[3], "V_freeze_over_x0": der[4],
           "gauss_errors": [float(e) for e in err], "seconds": time.time() - t0}
    return out


if __name__ == "__main__":
    jobs = [("lcdm", None, c) for c in H.COMBOS]
    for d in D0:
        jobs += [(mod, d, c) for c in H.COMBOS for mod in ("r1", "free")]
    if len(sys.argv) > 2:
        jobs = [j for j in jobs if str(j[1]) in sys.argv[2].split(",")]
    rows = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2, init) as pool:
        for o in pool.imap(job, jobs):
            rows.append(o)
            print(o["model"], o["delta0"], o["data"], round(o["chi2"], 3), np.round(o["exact_history"], 2), "sur", o["surrogate_chi2_at_start"] and round(o["surrogate_chi2_at_start"], 2),
                  "gain", round(o["last_predicted_gain"], 3), "c", round(o["c_de"], 3), "r", round(o["r"], 3), "h", round(o["h"], 4), "s", round(o["x_s_over_x0"], 3), flush=True)
    ref = json.loads((H.REPO / "data" / "v9_class_posteriors.json").read_text())["posteriors"]
    name = "fits.json" if len(sys.argv) < 3 else "fits_partial.json"
    for o in rows:
        for p in ref:
            if p["data"] == o["data"] and ((o["model"] == "lcdm" and p["model"] == "lcdm") or (o["model"] == "free" and p["model"] != "lcdm" and p["delta0"] == o["delta0"])):
                o["chi2_V9"] = p["chi2_min"]
                o["minus_V9"] = o["chi2"] - p["chi2_min"]
    (HERE / name).write_text(json.dumps({"fits": rows}, indent=1))
