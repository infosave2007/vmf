#!/usr/bin/env python3
"""Verdict table and best-fit physics from my own minima (refit.json)."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
import vlib as V
import refit as R

F = json.loads((R.HERE / "refit.json").read_text())["fits"]
g = {(f["model"], f["delta0"], f["data"]): f for f in F}
B = json.loads((R.HERE.parent / "H1_vacuum_compensation" / "fits.json").read_text())["fits"]  # numbers only, for comparison
b = {(f["model"], f["delta0"], f["data"]): f["chi2"] for f in B}
D0 = sorted({f["delta0"] for f in F if f["delta0"]})
out = {"table": [], "rule": {}, "physics": []}
for d in D0:
    near, a2, a4 = 0, 0, 0
    for c in V.COMBOS:
        if ("free", d, c) not in g:  # not refitted: the builder's number, marked
            g["free", d, c] = {"chi2": b["free", d, c], "r": math.nan}
        L, r1, fr = g["lcdm", None, c]["chi2"], g["r1", d, c]["chi2"], g["free", d, c]["chi2"]
        near += r1 - fr <= 4; a2 += r1 + 2 < L; a4 += r1 + 4 < L
        out["table"].append({"delta0": d, "data": c, "LCDM": L, "r1": r1, "free": fr, "r_free": g["free", d, c]["r"], "r1_minus_free": r1 - fr, "dAIC1": r1 - L + 2, "dAIC2": r1 - L + 4, "free_minus_LCDM": fr - L,
                             "mine_minus_builder_r1": r1 - b.get(("r1", d, c), math.nan), "mine_minus_builder_free": fr - b.get(("free", d, c), math.nan)})
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out["table"][-1].items()})
    out["rule"][str(d)] = {"within_4": int(near), "AIC_better_1par": int(a2), "AIC_better_2par": int(a4)}
print(out["rule"])


def growth(L):
    lx = CubicSpline(L.N, np.log(L.x))
    f = lambda n, y: [y[1], -(2 + 0.5 * lx(n, 1)) * y[1] + 1.5 * L.om * math.exp(-3 * n - lx(n)) * y[0]]  # noqa: E731
    s = solve_ivp(f, (-7, 0), [1, .9], t_eval=[-4.5, 0], rtol=1e-9, atol=1e-12)
    return s.y[0, 1] / s.y[0, 0]


def cpl(L):
    z = np.linspace(0, 2.4, 241); E = np.sqrt(np.interp(-np.log1p(z), L.N, L.x)); a = 1 / (1 + z)
    cum = lambda e: np.concatenate([[0], np.cumsum(0.5 * (1 / e[1:] + 1 / e[:-1]) * np.diff(z))])  # noqa: E731
    fl = L.om * (1 + z)**3 + L.orr * (1 + z)**4; o = 1 - L.om - L.orr; Dm = cum(E)

    def res(p):
        e = np.sqrt(fl + o * a**(-3 * (1 + p[0] + p[1])) * np.exp(-3 * p[1] * (1 - a)))
        return np.concatenate([(e / E - 1)[10::10], (cum(e)[10::10] / Dm[10::10] - 1)])
    return least_squares(res, [-.9, -.3]).x.tolist()


for f in F:
    if f["model"] == "r1":
        L = V.Late(f["Omega_m"], f["h"], f["c_de"], f["delta0"], r=1.0, n=2801)
        dr = L.dx + 3 * L.m + 4 * L.rad
        i = [k for k in range(len(dr) - 1) if dr[k] * dr[k + 1] < 0 and L.N[k] > -1.6]
        neg = L.N[L.rho < -1e-6]
        q0, qa = cpl(L)
        row = {"delta0": f["delta0"], "data": f["data"], "w0": float(L.w[-1]), "z_cross": math.expm1(-L.N[i[-1]]) if i else None, "CPL_w0": q0, "CPL_wa": qa, "h": f["h"], "Omega_m": f["Omega_m"], "sigma8": f["sigma8"],
               "min_rho_de": float(L.rho.min()), "rho_de_negative_above_z": math.expm1(-neg.max()) if len(neg) else None, "d3H2_drho": float(1 / (1 + L.scr[-1])), "x_s": L.s, "age_CLASS": f["age"], "D2": f["D2"],
               "rho_de_z3_over_today": float(np.interp(-math.log(4), L.N, L.rho) / L.rho[-1])}
        out["physics"].append(row); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
(R.HERE / "physics.json").write_text(json.dumps(out, indent=1))
