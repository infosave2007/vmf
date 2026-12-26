#!/usr/bin/env python3
"""Second pass with the dense local grid.

1. delta0=2 (strongly nonlinear, first pass did not converge) from the local surrogate, damped steps.
2. Control: thawing scalar without screening, r=0.
3. POST HOC: delta0=0.1, r=1 and free r.
4. Exact chi2 along the profile of r (free c_de) for delta0=0.3, 1: calibration of the surrogate profile.
Writes fits_more.json; merges improved delta0=2 minima into fits.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import h1lib as H
import surrogate as S
import fit as F

HERE = Path(__file__).resolve().parent
LOC = {}


def init():
    F.init()


def loc(d):
    if d not in LOC:
        LOC[d] = S.Sur(d, F.SZ, local=True)
    return LOC[d]


def job(a):
    model, d, combo, rfix = a
    m = H.mask(combo, F.SZ)
    s = S.Sur(0.3, F.SZ) if model == "quint" else loc(d)
    tl, th = s.T[0], s.T[-1]
    rl, rh = (0.0, 0.0) if model == "quint" else ((rfix, rfix) if rfix is not None else (s.R[0], s.R[-1]))
    f = lambda t, r: s.best_q(t, r, m)[0]  # noqa: E731
    ts, rs = np.linspace(tl, th, 31), np.linspace(rl, rh, 1 if rl == rh else 25)
    g = np.array([[f(t, r) for r in rs] for t in ts])
    i, j = np.unravel_index(np.nanargmin(g), g.shape)
    if rl == rh:
        o = minimize(lambda u: f(np.clip(u[0], tl, th), rl), [ts[i]], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
        t, r = float(np.clip(o.x[0], tl, th)), rl
    else:
        o = minimize(lambda u: f(np.clip(u[0], tl, th), np.clip(u[1], rl, rh)), [ts[i], rs[j]], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
        t, r = float(np.clip(o.x[0], tl, th)), float(np.clip(o.x[1], rl, rh))
    start = s.best_q(t, r, m)
    q, c = H.CEN + start[1], t * s.cm(r)
    F.SUR[d] = s
    best, hist, gain, err = F.refine(q, c, r, d, m, "free" if rl != rh else "r1", combo)
    chi, q, c, r, v, der = best
    return {"model": model, "delta0": d, "data": combo, "r_fixed": rfix, "chi2": chi, "chi2_parts": H.parts(v, combo, F.SZ), "surrogate_chi2_at_start": start[0],
            "exact_history": hist, "last_predicted_gain": gain, **{n: float(x) for n, x in zip(H.mc.NAMES[:7], q)}, "c_de": c, "r": r,
            "h": der[0], "Omega_m": der[1], "sigma8": der[2], "x_s_over_x0": der[3], "V_freeze_over_x0": der[4]}


if __name__ == "__main__":
    J = [("quint", 0.3, c, 0.0) for c in H.COMBOS]
    J += [("free", 2.0, c, None) for c in H.COMBOS] + [("r1", 2.0, c, 1.0) for c in H.COMBOS]
    J += [(m, 0.1, c, r) for c in H.COMBOS for m, r in (("r1", 1.0), ("free", None))]
    J += [("profile", d, c, r) for d in (0.3, 1.0) for c in ("planck_desi", "planck_desi_pantheonplus", "planck_desi_dovekie") for r in (0.6, 0.7, 0.9)]
    rows = []
    with Pool(2, init) as pool:
        for o in pool.imap(job, J):
            rows.append(o)
            print(o["model"], o["delta0"], o["data"], round(o["chi2"], 2), np.round(o["exact_history"], 2), "sur", round(o["surrogate_chi2_at_start"], 2), "gain", round(o["last_predicted_gain"], 2),
                  "c", round(o["c_de"], 3), "r", round(o["r"], 3), "h", round(o["h"], 4), "s", round(o["x_s_over_x0"], 3), flush=True)
    (HERE / "fits_more.json").write_text(json.dumps({"fits": rows}, indent=1))
    D = json.loads((HERE / "fits.json").read_text())
    for f in D["fits"]:
        for o in rows:
            if o["delta0"] == 2.0 and f["delta0"] == 2.0 and (o["model"], o["data"]) == (f["model"], f["data"]) and o["chi2"] < f["chi2"]:
                f.update({k: v for k, v in o.items() if k != "r_fixed"})
                f["second_pass"] = True
    (HERE / "fits.json").write_text(json.dumps(D, indent=1))
