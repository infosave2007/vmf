#!/usr/bin/env python3
"""Verifier (c): Hayward exterior, M = 10 Msun, ell = 2.2017 km (units ell = 1).  Exact series in eps over the rationals.
Background jet from the actual metric functions (sympy differentiation).  Directions: the builder's (seed 4004) so that
the limits can be compared number by number, plus fresh ones.  Generic and axial (h_t_phi, h_r_phi of t, r, theta).
Quantity tested: the eps -> 0 limit of the lifted psi, of the resummed Hayward Lagrangian (action B) and of Z_3 (action A).
Also Schwarzschild of the same mass at r = 3GM."""
from __future__ import annotations

import json
import math
import random
import sys
from fractions import Fraction as Fr

import sympy as sp

import v_engine as V

sys.path.insert(0, "..")
import j_engine as BE  # only random_jet, to regenerate the builder's directions

out = {"script": "v3_hayward.py", "CAP": V.CAP}
M = Fr(1476625, 220170)          # 10 * 1.476625 km / 2.2017 km
out["M/ell"] = float(M)
t, r, th, ph = sp.symbols("t r theta phi")
Ms = sp.Rational(M.numerator, M.denominator)


def bg_jet(fexpr, r0):
    g = sp.diag(-fexpr, 1 / fexpr, r ** 2, r ** 2 * sp.cos(th) ** 2)   # theta = pi/2 + u, at u = 0
    return V.jet_from_functions(g, {t: sp.Integer(0), r: sp.Rational(r0.numerator, r0.denominator), th: sp.Integer(0), ph: sp.Integer(0)})


def sph_static(fexpr, r0):
    rr = sp.Rational(r0.numerator, r0.denominator)
    f0, f1, f2 = [Fr(int(sp.numer(e)), int(sp.denom(e))) for e in (fexpr.subs(r, rr), sp.diff(fexpr, r).subs(r, rr), sp.diff(fexpr, r, 2).subs(r, rr))]
    # (R2d, eta, tau, psi) for N = 1 (v0_reduction.json, B_static_blocks)
    return -f2, f1 / r0, f1 ** 2 / (2 * r0 * r0), (1 - f0) / (r0 * r0), f0


def L_hayward_num(R2, eta, tau, psi):
    P = float(psi)
    lg = math.log(abs((1 - P) / P))
    return (2 * P * (1 - 3 * P) / (1 - P) ** 2 - 4 / (1 - P) ** 2 * float(eta) + (1 - P / (1 - P) + 2 * P * lg) * float(R2)
            + 2 * (-1 / (1 - P) ** 2 + 2 * lg - 2 / (1 - P)) * float(eta ** 2 - tau))


def limits(bg, h):
    inv = V.invariants(bg, h)
    bl = V.blocks(inv)
    La, Lb, P0 = V.hayward_parts(bl)
    lam = math.log(abs(float((1 - P0) / P0)))
    pol, rat = V.Z3_density(inv)
    z3 = pol + rat
    hay = [float(La.coef(k)) + lam * float(Lb.coef(k)) for k in range(3)]
    return {"P0": P0, "hay": hay, "Z3_0": z3.coef(0), "Z3_1": z3.coef(1), "Z3_2": z3.coef(2), "P1": bl["P"].coef(1),
            "val Z3inv, Dn": [inv["Z3"].v, bl["Dn"].v]}


rngb = random.Random(4004)
cv = lambda v: Fr(v)
gA = BE.random_jet(rngb, cv)
gB = BE.random_jet(rngb, cv)
ax_mask = lambda a, b: (a, b) in ((0, 3), (1, 3))
aA = BE.random_jet(rngb, cv, mask=ax_mask, coords=[0, 1, 2])
aB = BE.random_jet(rngb, cv, mask=ax_mask, coords=[0, 1, 2])
rngv = random.Random(6006)
vA = V.rand_jet(rngv)
vB = V.rand_jet(rngv)
wA = V.rand_jet(rngv, mask=ax_mask, coords=(0, 1, 2))
wB = V.rand_jet(rngv, mask=ax_mask, coords=(0, 1, 2))
mk = lambda A, B: {"A": A, "B": B, "A+B": V.comb(A, B), "A-B": V.comb(A, B, 1, -1)}
families = {"generic (builder dirs)": mk(gA, gB), "axial (builder dirs)": mk(aA, aB),
            "generic (verifier dirs)": mk(vA, vB), "axial (verifier dirs)": mk(wA, wB)}
_mx = lambda X: max(max(abs(v) for v in X.values()), 1e-300)
par = lambda X: float(abs(X["A+B"] + X["A-B"] - 2 * X["A"] - 2 * X["B"]) / _mx(X))
addd = lambda X: float(abs(X["A+B"] - X["A"] - X["B"]) / _mx(X))


def run(fexpr, r0, label):
    bg = bg_jet(fexpr, r0)
    R2, eta, tau, psi, f0 = sph_static(fexpr, r0)
    L0 = L_hayward_num(R2, eta, tau, psi)
    Z3sph = 6 * psi ** 3 + 12 * psi ** 2 * eta + 3 * psi ** 2 * R2 - 12 * psi * (tau - eta ** 2)
    res = {"r/ell": float(r0), "f": float(f0), "ell^2 psi": float(psi), "spherical L_hayward": L0, "spherical Z3": float(Z3sph)}
    for fam, dirs in families.items():
        L = {n: limits(bg, h) for n, h in dirs.items()}
        e = {"limit of lifted psi / psi": {n: float(v["P0"] / psi) for n, v in L.items()},
             "limit of L_hayward": {n: v["hay"][0] for n, v in L.items()},
             "D1 max rel dev of L_hayward from spherical": max(abs(v["hay"][0] - L0) / abs(L0) for v in L.values()),
             "limit of Z3 (action A)": {n: float(v["Z3_0"]) for n, v in L.items()},
             "D1 max rel dev of Z3 from spherical": float(max(abs(v["Z3_0"] - Z3sph) / abs(Z3sph) for v in L.values())) if Z3sph != 0 else
             {"spherical value is 0; limits": [str(v["Z3_0"]) for v in L.values()]},
             "valuations (I_Rh3, Dn)": {n: v["val Z3inv, Dn"] for n, v in L.items()},
             "D2 additivity defect of L_hayward first order (meaningful only if D1 passes)": addd({n: v["hay"][1] for n, v in L.items()}),
             "D3 parallelogram defect of L_hayward second order (meaningful only if D1, D2 pass)": par({n: v["hay"][2] for n, v in L.items()}),
             "D2 additivity defect of Z3 first order": addd({n: v["Z3_1"] for n, v in L.items()}),
             "D3 parallelogram defect of Z3 second order": par({n: v["Z3_2"] for n, v in L.items()}),
             }
        res[fam] = e
    out[label] = res
    print(label, json.dumps(res, indent=1), flush=True)


fH = 1 - 2 * Ms * r ** 2 / (r ** 3 + 2 * Ms)
# outer horizon: r^3 - 2 M r^2 + 2 M = 0
rp = max(float(s) for s in sp.Poly(r ** 3 - 2 * Ms * r ** 2 + 2 * Ms, r).nroots() if abs(sp.im(s)) < 1e-12)
out["r_plus/ell"] = rp
out["r_plus_km"] = rp * 2.2017
run(fH, Fr(1.05 * rp).limit_denominator(10 ** 6), "hayward 1.05 r_plus")
run(fH, 3 * M, "hayward 3GM")
run(fH, 10 * M, "hayward 10GM")
run(1 - 2 * Ms / r, 3 * M, "schwarzschild 3GM")
out["builder_numbers_for_comparison (max rel dev of L_hayward, generic/axial)"] = {
    "1.05 r_plus": [0.040, 0.060], "3GM": [0.0078, 0.0095], "10GM": [8.9e-5, 9.2e-5],
    "Z3: 1.05 r_plus": [0.038, 0.058], "Z3: 3GM": [0.013, 0.016], "Z3: 10GM": [3.5e-4, 3.6e-4],
    "schwarzschild 3GM: B D2 generic 6.7e-4, axial D3 1.2e-3; A D2 generic 0.078, axial D3 2.1e-4": None}
with open("v3_hayward.json", "w") as fh:
    json.dump(out, fh, indent=1)
