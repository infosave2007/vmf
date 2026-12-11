#!/usr/bin/env python3
"""Verifier: the SURROGATE quasinormal mode (declared by the builder; not derived from the 4D action) recomputed with a
different method: time-domain evolution of  psi_tt = psi_xx - V psi  (x = tortoise coordinate) and a damped-sinusoid fit,
instead of the builder's 3rd-order WKB.  Same potential V = f [ l(l+1)/r^2 - 6 m/r^3 + 2 m'/r^2 ], l = 2.
Units M = 1; ell/M = 2.2017/(10*1.476625)."""
from __future__ import annotations

import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

out = {"script": "v5_qnm_timedomain.py", "status": "SURROGATE potential (GR + effective fluid), not the 4D theory"}
L2 = (2.2017 / (10 * 1.476625)) ** 2   # ell^2 / M^2
out["ell^2/M^2"] = L2


def make(l2):
    m = lambda r: r ** 3 / (r ** 3 + 2 * l2)
    mp_ = lambda r: 6 * l2 * r ** 2 / (r ** 3 + 2 * l2) ** 2
    f = lambda r: 1 - 2 * m(r) / r
    V = lambda r: f(r) * (6 / r ** 2 - 6 * m(r) / r ** 3 + 2 * mp_(r) / r ** 2)
    return f, V


def evolve(l2, dx=0.04, xmin=-260.0, xmax=460.0, T=300.0, x_src=20.0, x_obs=20.0):
    f, V = make(l2)
    x = np.arange(xmin, xmax + dx / 2, dx)
    i0 = int(np.argmin(abs(x)))
    r0 = 4.0
    fw = solve_ivp(lambda s, y: f(y), (x[i0], x[-1]), [r0], t_eval=x[i0:], rtol=1e-12, atol=1e-13, method="DOP853")
    bw = solve_ivp(lambda s, y: f(y), (x[i0], x[0]), [r0], t_eval=x[i0::-1], rtol=1e-12, atol=1e-14, method="DOP853")
    r = np.concatenate([bw.y[0][::-1][:-1], fw.y[0]])
    Vx = V(r)
    dt = dx / 2
    nst = int(T / dt)
    psi = np.exp(-((x - x_src) ** 2) / (2 * 3.0 ** 2))
    old = psi.copy()
    iobs = int(np.argmin(abs(x - x_obs)))
    rec = np.empty(nst)
    c = (dt / dx) ** 2
    for n in range(nst):
        new = np.empty_like(psi)
        new[1:-1] = 2 * psi[1:-1] - old[1:-1] + c * (psi[2:] - 2 * psi[1:-1] + psi[:-2]) - dt * dt * Vx[1:-1] * psi[1:-1]
        new[0] = new[-1] = 0.0
        old, psi = psi, new
        rec[n] = psi[iobs]
    t = dt * (np.arange(nst) + 1)
    return t, rec


def fit(t, y, ta, tb, w0=0.3737, g0=0.0889):
    msk = (t >= ta) & (t <= tb)
    tt, yy = t[msk] - ta, y[msk]
    sc = np.max(abs(yy))
    res = lambda p: (p[0] * np.exp(-p[2] * tt) * np.cos(p[3] * tt) + p[1] * np.exp(-p[2] * tt) * np.sin(p[3] * tt) - yy) / sc
    best = None
    for a0 in (sc, -sc):
        s = least_squares(res, [a0, 0.0, g0, w0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if best is None or s.cost < best.cost:
            best = s
    return best.x[3], best.x[2], float(np.sqrt(2 * best.cost / len(tt)))


rows = {}
for dx in (0.04, 0.02):
    tS, yS = evolve(0.0, dx=dx)
    tH, yH = evolve(L2, dx=dx)
    for (ta, tb) in ((80.0, 170.0), (90.0, 190.0), (100.0, 200.0), (110.0, 210.0), (120.0, 220.0)):
        wS, gS, eS = fit(tS, yS, ta, tb)
        wH, gH, eH = fit(tH, yH, ta, tb)
        rows[f"dx={dx}, window=[{ta},{tb}]"] = {"Schwarzschild M*omega": [float(wS), float(-gS)], "Hayward M*omega": [float(wH), float(-gH)],
                                                 "rel shift Re": float(wH / wS - 1), "rel shift Im": float(gH / gS - 1), "fit rms (rel)": [eS, eH]}
        print(dx, ta, tb, rows[f"dx={dx}, window=[{ta},{tb}]"], flush=True)
out["fits"] = rows
out["reference"] = {"Schwarzschild exact (Leaver)": [0.37367, -0.08896], "builder WKB3 Schwarzschild": [0.37316, -0.08922],
                    "builder WKB3 Hayward": [0.37383, -0.08886], "builder shifts": [1.8e-3, -4.0e-3]}
with open("v5_qnm_timedomain.json", "w") as fh:
    json.dump(out, fh, indent=1)
