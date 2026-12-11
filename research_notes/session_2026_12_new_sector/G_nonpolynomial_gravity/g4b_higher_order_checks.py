#!/usr/bin/env python3
"""G step 4b: the same 2D checks at orders n = 4 and 5 (Vaidya-type ansatz with N = 1, FLRW with perfect fluid, LTB dust at n = 4)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import sympy as sp

from g_engine2d import euler_lagrange_2d

OUT = Path(__file__).with_suffix(".json")
res = {}
T0 = time.time()
v, r, t = sp.symbols("v r t", positive=True)
psi = sp.Function("psi")(v, r)
H = sp.Function("H")(t)
for n in (4, 5):
    # Vaidya-type: ds^2 = -f dv^2 + 2 dv dr, f = 1 - r^2 psi(v, r)
    bg = {"A": 1 - r ** 2 * psi, "B": sp.Integer(1), "C": sp.Integer(0), "R": r}
    E = euler_lagrange_2d(n, bg, lambda e: sp.diff(e, v), lambda e: sp.diff(e, r))
    W = r ** 3 * psi ** n
    f = 1 - r ** 2 * psi
    out = {"E_A": str(E["A"]), "E_B - 2 d_r W": str(sp.simplify(E["B"] - 2 * sp.diff(W, r))),
           "E_C - (-d_v W + f d_r W)": str(sp.simplify(E["C"] - (-sp.diff(W, v) + f * sp.diff(W, r))))}
    W0 = sp.Symbol("W0", positive=True)
    out["E_R on r^3 psi^n = W0"] = str(sp.simplify(E["R"].subs(psi, (W0 / r ** 3) ** sp.Rational(1, n)).doit()))
    res[f"vaidya_n{n}"] = out
    print("vaidya", n, out, round(time.time() - T0, 1), flush=True)
    bgF = {"A": 1 - H ** 2 * r ** 2, "B": -H * r, "C": sp.Integer(1), "R": r}
    E = euler_lagrange_2d(n, bgF, lambda e: sp.diff(e, t), lambda e: sp.diff(e, r))
    Hd = sp.diff(H, t)
    rho8 = 3 * H ** (2 * n)
    p8 = -3 * H ** (2 * n) - 2 * n * H ** (2 * n - 2) * Hd
    out = {"A": str(sp.simplify(E["A"] - r ** 2 * rho8)), "B": str(sp.simplify(E["B"] + 2 * r ** 3 * rho8 * H)),
           "C": str(sp.simplify(E["C"] + r ** 2 * (rho8 * H ** 2 * r ** 2 + p8))), "R": str(sp.simplify(E["R"] + 4 * r * p8))}
    res[f"flrw_n{n}"] = out
    print("flrw", n, out, round(time.time() - T0, 1), flush=True)
    OUT.write_text(json.dumps(res, indent=1))

# LTB at n = 4
tau, rho = sp.symbols("tau rho", positive=True)
Rk = sp.symbols("R0:8", positive=True)
m = sp.Function("m")(rho)
Wf = sp.Function("W", positive=True)(rho)
n = 4
S = sp.sqrt(Rk[0] ** 2 * (2 * m / Rk[0] ** 3) ** sp.Rational(1, n) + Wf - 1)
Drho = lambda e: sp.diff(e, rho) + sum(Rk[k + 1] * sp.diff(e, Rk[k]) for k in range(7))
Rdot = [-S]
for k in range(6):
    Rdot.append(Drho(Rdot[-1]))
Dtau = lambda e: sum(Rdot[k] * sp.diff(e, Rk[k]) for k in range(7))
E = euler_lagrange_2d(n, {"A": sp.Integer(1), "B": sp.Integer(0), "C": Rk[1] ** 2 / Wf, "R": Rk[0]}, Dtau, Drho)
res["ltb_n4"] = {"E_B": str(E["B"]), "E_C": str(E["C"]), "E_R": str(E["R"]),
                 "E_A - 2 m'/sqrt(1+E)": str(sp.simplify(E["A"] - 2 * sp.diff(m, rho) / sp.sqrt(Wf)))}
print("ltb 4", res["ltb_n4"], round(time.time() - T0, 1), flush=True)
res["runtime_s"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1))
