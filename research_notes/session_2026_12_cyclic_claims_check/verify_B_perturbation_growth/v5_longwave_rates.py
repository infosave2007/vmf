#!/usr/bin/env python3
"""Verifier, B4 (c): growth rate of the tilt variable q-1 for p = w rho in the LONG-WAVE domain, measured with the own PDE code
(v3_lib, finite differences; no growth formula inside the measurement).
Why a separate test: in the bounce runs with w = 10 the universe is never larger than ~1.75 l and c_s = sqrt(10) c, so the
long-wave law cannot be tested there.  Here the run starts on a slice with background density x_i and curvature radius
a_i = 400 c_s/H (wavelength >> sound horizon) with exact constraint-satisfying P1-type data and is evolved in the direction in
which the wavelength stays outside the sound horizon AND the tilt mode dominates q-1:
   GR regime (x << 1): contraction;   saturated regime (x >> 1): expansion.
Measured: local slope d ln qdev / d ln a_c at several x (central differences of the time series).
The checker's law lambda = 3w - (3/2)(1+w)/(1+x) is printed next to it for comparison only.
First version of this script used one straight-line slope per run and tried expansion in the GR regime; for w = 10 the mode
then enters the sound horizon within 0.3 e-folds (aH ~ a^-15.5) and the slope is meaningless.  Kept here as a note."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import DOP853
import v3_lib as L

def init_general(G, xi, ai, sign, A):
    c, s = G.c, G.s; one = np.ones(G.n)
    u = xi * (1 + A * c ** 2); tan_up = -2 * xi * A * s ** 2
    kap = one / ai ** 2
    x = u + tan_up / 3
    eps = 1 / (1 + u); ss = u * eps
    Hr = sign * np.sqrt(ss - kap)
    Hp = Hr + eps ** 2 * tan_up / (2 * Hr)
    return np.concatenate([np.log(ai) * one, np.log(ai) * one, Hr, Hp, np.log(u), np.log(x)])

def run(w, xi, sign, A, x_stop, n=64):
    cs = max(1.0, np.sqrt(w))
    H = np.sqrt(xi / (1 + xi))
    ai = 400 * cs / H
    G = L.Grid(n); mod = L.Model(G, w)
    Y = init_general(G, xi, ai, sign, A)
    d0 = mod.diag(Y)
    sol = DOP853(mod.rhs, 0.0, Y, t_bound=np.inf, rtol=1e-12, atol=1e-18, max_step=0.01 / (H * (1 + w)))
    la, lq, lx = [np.log(d0["a_c"])], [np.log(d0["qdev"])], [np.log(d0["x_c"])]
    cmax = 0.0; ns = 0
    while True:
        sol.step(); ns += 1
        sol.max_step = 0.01 / ((1 + w) * abs(sol.y[2 * n]) + 1e-300)      # keep ~0.01/(1+w) e-folds per step (Hr at the first point)
        d = mod.diag(sol.y)
        la.append(np.log(d["a_c"])); lq.append(np.log(d["qdev"])); lx.append(np.log(d["x_c"]))
        cmax = max(cmax, d["cM"], d["cP"], d["cH"])
        if (sign > 0 and d["x_c"] < x_stop) or (sign < 0 and d["x_c"] > x_stop) or d["qdev"] > 3e-2 or ns > 200000:
            break
    return np.array(la), np.array(lq), np.array(lx), cmax, ai

def slopes(la, lq, lx, targets):
    res = {}
    for xt in targets:
        i = int(np.argmin(np.abs(lx - np.log(xt))))
        if i < 5 or i > len(la) - 6:
            continue
        res[xt] = float((lq[i + 5] - lq[i - 5]) / (la[i + 5] - la[i - 5]))
    return res

out = {"rows": []}
plan = []
for wn, w in (("0", 0.0), ("1/3", 1 / 3), ("1", 1.0), ("10", 10.0), ("50", 50.0)):
    plan.append((wn, w, "GR x<<1, contraction", 1e-10, -1, 1e-3, 1e-3, [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]))
    plan.append((wn, w, "saturated x>>1, expansion", 1e14, +1, 1e-10, 1e3, [1e13, 1e12, 1e10, 1e8, 1e6, 1e4]))
for wn, w, regime, xi, sign, A, xstop, targets in plan:
    la, lq, lx, cmax, ai = run(w, xi, sign, A, xstop)
    sl = slopes(la, lq, lx, targets)
    row = {"w": wn, "regime": regime, "x_i": xi, "a_i": ai, "A": A, "x_end": float(np.exp(lx[-1])), "dlna": float(la[-1] - la[0]),
           "growth_total": float(np.exp(lq[-1] - lq[0])), "constraints_max": float(cmax),
           "measured": {f"x={k:g}": v for k, v in sl.items()},
           "checker_law": {f"x={k:g}": 3 * w - 1.5 * (1 + w) / (1 + k) for k in sl}}
    row["max_abs_diff"] = max(abs(sl[k] - (3 * w - 1.5 * (1 + w) / (1 + k))) for k in sl) if sl else None
    row["max_rel_diff"] = max(abs(sl[k] - (3 * w - 1.5 * (1 + w) / (1 + k))) / max(1e-9, abs(3 * w - 1.5 * (1 + w) / (1 + k))) for k in sl) if sl else None
    out["rows"].append(row); print(json.dumps(row), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
