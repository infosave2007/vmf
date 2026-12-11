#!/usr/bin/env python3
"""Verifier, Step 0: spherical reduction of the 4D lift of arXiv:2602.16773.
Route differs from the builder: (A) actual non-static spherical metric FUNCTIONS (random polynomials in t, r), 4D
invariants by the verifier engine, 2D quantities by a separate sympy 2D computation; (B) Euler-Lagrange equations of the
reduced Lagrangian by sympy for static (N, f) and FLRW (N, a, k); (C) Friedmann constraint of R^2 and Ric^2 (no H^4 term).
"""
from __future__ import annotations

import json
import random
from fractions import Fraction as Fr

import sympy as sp

import v_engine as V

out = {"script": "v0_reduction.py"}
t, r, th, ph = sp.symbols("t r theta phi")

# ------------------------------------------------------------------ (A) generic non-static spherical metric functions
rng = random.Random(4242)


def rpoly(c0):
    q = lambda: sp.Rational(rng.randint(-9, 9), 10)
    return c0 + q() * t + q() * r + q() * t * t + q() * t * r + q() * r * r + q() * t ** 3 / 3 + q() * r ** 2 * t


def two_d_quantities(q, phi, X):
    """R2d, eta = box(phi)/phi, tau = (nabla nabla phi)^2/phi^2, psi = (1 - (d phi)^2)/phi^2 for a 2D metric q(X)."""
    qi = q.inv()
    G = [[[sum(qi[a, e] * (sp.diff(q[e, b], X[c]) + sp.diff(q[e, c], X[b]) - sp.diff(q[b, c], X[e])) for e in range(2)) / 2
           for c in range(2)] for b in range(2)] for a in range(2)]
    # R^0_{101}
    def Riem(a, b, c, d):
        return (sp.diff(G[a][d][b], X[c]) - sp.diff(G[a][c][b], X[d])
                + sum(G[a][c][e] * G[e][d][b] - G[a][d][e] * G[e][c][b] for e in range(2)))
    Ric = sp.Matrix(2, 2, lambda b, d: sum(Riem(a, b, a, d) for a in range(2)))
    R2 = sum(qi[a, b] * Ric[a, b] for a in range(2) for b in range(2))
    H = sp.Matrix(2, 2, lambda a, b: sp.diff(phi, X[a], X[b]) - sum(G[e][a][b] * sp.diff(phi, X[e]) for e in range(2)))
    box = sum(qi[a, b] * H[a, b] for a in range(2) for b in range(2))
    HH = sum(qi[a, c] * qi[b, d] * H[a, b] * H[c, d] for a in range(2) for b in range(2) for c in range(2) for d in range(2))
    chi = sum(qi[a, b] * sp.diff(phi, X[a]) * sp.diff(phi, X[b]) for a in range(2) for b in range(2))
    return R2, box / phi, HH / phi ** 2, (1 - chi) / phi ** 2


def fr(x):
    x = sp.nsimplify(x)
    return Fr(int(sp.numer(x)), int(sp.denom(x)))


resA = []
maxres = Fr(0)
for trial in range(5):
    A = rpoly(sp.Rational(13, 10))
    B = rpoly(sp.Rational(3, 10))
    C = rpoly(sp.Rational(11, 10))
    Phi = rpoly(sp.Rational(17, 10))
    pt = {t: sp.Rational(rng.randint(-3, 3), 20), r: sp.Rational(rng.randint(-3, 3), 20), th: sp.Integer(0), ph: sp.Integer(0)}
    g4 = sp.Matrix([[-A, B, 0, 0], [B, C, 0, 0], [0, 0, Phi ** 2, 0], [0, 0, 0, Phi ** 2 * sp.cos(th) ** 2]])
    jet = V.jet_from_functions(g4, pt)
    inv = V.invariants(jet)
    bl = V.blocks(inv)
    q2 = sp.Matrix([[-A, B], [B, C]])
    R2, eta, tau, psi = [fr(sp.simplify(e).subs(pt)) for e in two_d_quantities(q2, Phi, [t, r])]
    Om = R2 + 2 * eta + 2 * psi
    Sig = R2 * R2 / 4 - R2 * psi - 2 * eta ** 2 + 4 * tau + psi ** 2
    checks = {
        "P - psi": bl["P"].coef(0) - psi, "Hc - eta": bl["Hc"].coef(0) - eta, "T - tau": bl["T"].coef(0) - tau,
        "K - R2d": bl["K"].coef(0) - R2,
        "I_R - (R2d - 4 eta + 2 psi)": inv["R"].coef(0) - (R2 - 4 * eta + 2 * psi),
        "I_C2 - Omega^2/3": inv["C2"].coef(0) - Om ** 2 / 3, "I_C3 - Omega^3/18": inv["C3"].coef(0) - Om ** 3 / 18,
        "I_Rh2 - Sigma": inv["Z2"].coef(0) - Sig,
        "I_Rh3 - formula": inv["Z3"].coef(0) - (-Fr(3, 2) * R2 * eta ** 2 + 3 * R2 * tau + 3 * eta ** 2 * psi - 6 * tau * psi),
        "I_R2C - formula": inv["R2C"].coef(0) - (-Om * ((eta ** 2 - 2 * tau) + Sig / 3)),
        "GB - 4(psi R2d + 2(eta^2 - tau))": inv["GB"].coef(0) - 4 * (psi * R2 + 2 * (eta ** 2 - tau)),
    }
    maxres = max(maxres, max(abs(v) for v in checks.values()))
    resA.append({"trial": trial, "psi": float(psi), "eta": float(eta), "tau": float(tau), "R2d": float(R2),
                 "residuals": {k: str(v) for k, v in checks.items()}})
out["A_generic_nonstatic_spherical_functions"] = {"trials": resA, "max_abs_residual": str(maxres), "pass": maxres == 0}
print("A max residual", maxres, flush=True)

# ------------------------------------------------------------------ (B) reduced Euler-Lagrange equations
psi_s = sp.Symbol("psi", positive=True)
ell = sp.Symbol("ell", positive=True)


def H_triplet(Hfun):
    """H2, H3, H4 from the one-function relation (TeX label eq:HiFuncH), Lambda = Lambda' = 0."""
    Hp = sp.diff(Hfun, psi_s)
    H3 = sp.Rational(2, 3) * Hp
    H2 = Hfun - sp.Rational(2, 3) * psi_s * Hp
    H4 = -psi_s / 6 * sp.integrate(sp.simplify(Hp / psi_s ** 2), psi_s)
    return sp.simplify(H2), sp.simplify(H3), sp.simplify(H4)


cases = {
    "GR  H = 6 psi": 6 * psi_s,
    "n=2 H = 6 psi^2": 6 * psi_s ** 2,
    "n=3 H = 6 psi^3": 6 * psi_s ** 3,
    "n=4 H = 6 psi^4": 6 * psi_s ** 4,
}
trip = {k: H_triplet(v) for k, v in cases.items()}
# Hayward: functions exactly as printed in the paper (Sec. 4.1), l = ell
Hhay = 6 * psi_s / (1 - ell ** 2 * psi_s)
trip["Hayward (paper functions)"] = (2 * psi_s * (1 - 3 * ell ** 2 * psi_s) / (1 - ell ** 2 * psi_s) ** 2,
                                     4 / (1 - ell ** 2 * psi_s) ** 2,
                                     1 - ell ** 2 * psi_s / (1 - ell ** 2 * psi_s) + 2 * ell ** 2 * psi_s * sp.log((1 - ell ** 2 * psi_s) / psi_s))
cases["Hayward (paper functions)"] = Hhay
out["B_H_triplets"] = {k: [str(x) for x in v] for k, v in trip.items()}
# consistency of the paper's Hayward triplet with the one-function relations (up to the trivial Lambda' psi term)
h2, h3, h4 = trip["Hayward (paper functions)"]
out["B_hayward_triplet_checks"] = {
    "H3 - (2/3)H'": str(sp.simplify(h3 - sp.Rational(2, 3) * sp.diff(Hhay, psi_s))),
    "H2 - (H - (2/3) psi H')": str(sp.simplify(h2 - (Hhay - sp.Rational(2, 3) * psi_s * sp.diff(Hhay, psi_s)))),
    "H3 - (4 H4 - 4 psi H4')": str(sp.simplify(h3 - (4 * h4 - 4 * psi_s * sp.diff(h4, psi_s)))),
    "order ell^2 of (H2,H3,H4)": [str(sp.simplify(sp.series(x, ell, 0, 3).removeO().coeff(ell, 2))) for x in (h2, h3, h4)],
}

# static sector
N = sp.Function("N")(r)
f = sp.Function("f")(r)
q_st = sp.Matrix([[-N ** 2 * f, 0], [0, 1 / f]])
R2, eta, tau, psi = [sp.simplify(e) for e in two_d_quantities(q_st, r, [t, r])]
out["B_static_blocks"] = {"R2d": str(R2), "eta": str(eta), "tau": str(tau), "psi": str(psi)}
stat = {}
for name, (H2, H3, H4) in trip.items():
    Hf = cases[name]
    S = lambda e: e.subs(psi_s, psi)
    Lag = N * r ** 2 * (S(H2) - S(H3) * eta + S(H4) * R2 + 2 * S(sp.diff(H4, psi_s)) * (eta ** 2 - tau))
    EN = sp.euler_equations(Lag, [N], [r])[0].lhs
    Ef = sp.euler_equations(Lag, [f], [r])[0].lhs
    tgtN = sp.diff(r ** 3 * S(Hf), r) / 3
    res_N = sp.simplify(EN - tgtN)
    # E_f should be proportional to N' H'(psi): check E_f vanishes at N' = N'' = 0 and E_f/(N' H'(psi)) is free of f', f''
    Ef0 = sp.simplify(Ef.subs(sp.Derivative(N, (r, 2)), 0).subs(sp.Derivative(N, r), 0))
    ratio = sp.simplify(Ef / (sp.Derivative(N, r) * S(sp.diff(Hf, psi_s))))
    stat[name] = {"E_N - (r^3 H(psi))'/3": str(res_N), "E_f at N'=0": str(Ef0), "E_f/(N' H'(psi))": str(ratio)}
    print("static", name, stat[name], flush=True)
out["B_static_EL"] = stat

# FLRW sector with lapse and curvature k
Nt = sp.Function("N")(t)
a = sp.Function("a")(t)
k = sp.Symbol("k")
q_fl = sp.Matrix([[-Nt ** 2, 0], [0, a ** 2 / (1 - k * r ** 2)]])
R2, eta, tau, psi = [sp.simplify(e) for e in two_d_quantities(q_fl, a * r, [t, r])]
out["B_flrw_blocks_at_N=1"] = {kk: str(sp.simplify(v.subs(Nt, 1).doit())) for kk, v in (("R2d", R2), ("eta", eta), ("tau", tau), ("psi", psi))}
fl = {}
sqrtq_phi2 = Nt * a / sp.sqrt(1 - k * r ** 2) * (a * r) ** 2
for name, (H2, H3, H4) in trip.items():
    Hf = cases[name]
    S = lambda e: e.subs(psi_s, psi)
    Lag = sqrtq_phi2 * (S(H2) - S(H3) * eta + S(H4) * R2 + 2 * S(sp.diff(H4, psi_s)) * (eta ** 2 - tau))
    EN = sp.euler_equations(Lag, [Nt], [t])[0].lhs
    EN1 = EN.subs(Nt, 1).doit()
    tgt = (a ** 3 * r ** 2 / sp.sqrt(1 - k * r ** 2)) * Hf.subs(psi_s, (sp.diff(a, t) ** 2 + k) / a ** 2)
    res = sp.simplify(EN1 - tgt)
    fl[name] = {"E_N(N=1) - sqrt(q) phi^2 H(H^2 + k/a^2)": str(res)}
    print("flrw", name, fl[name], flush=True)
out["B_flrw_EL"] = fl

# ------------------------------------------------------------------ (C) quadratic polynomials give no H^4 term
Nn = sp.Function("N")(t)
aa = sp.Function("a")(t)
g = sp.diag(-Nn ** 2, aa ** 2, aa ** 2, aa ** 2)
X4 = sp.symbols("t x y z")
X4 = (t,) + X4[1:]
gi = g.inv()
Gam = [[[sum(gi[i, e] * (sp.diff(g[e, j], X4[l]) + sp.diff(g[e, l], X4[j]) - sp.diff(g[j, l], X4[e])) for e in range(4)) / 2
         for l in range(4)] for j in range(4)] for i in range(4)]
Riem = lambda i, j, l, m: (sp.diff(Gam[i][m][j], X4[l]) - sp.diff(Gam[i][l][j], X4[m])
                           + sum(Gam[i][l][e] * Gam[e][m][j] - Gam[i][m][e] * Gam[e][l][j] for e in range(4)))
Ric = sp.Matrix(4, 4, lambda j, m: sp.simplify(sum(Riem(i, j, i, m) for i in range(4))))
Rs = sp.simplify(sum(gi[i, j] * Ric[i, j] for i in range(4) for j in range(4)))
Ric2 = sp.simplify(sum(gi[i, l] * gi[j, m] * Ric[i, j] * Ric[l, m] for i in range(4) for j in range(4) for l in range(4) for m in range(4)))
Hh, Hd, Hdd = sp.symbols("H Hdot Hddot")
resC = {}
for nm, dens in (("R", Rs), ("R^2", Rs ** 2), ("Ric^2", Ric2)):
    EN = sp.euler_equations(Nn * aa ** 3 * dens, [Nn], [t])[0].lhs.subs(Nn, 1).doit()
    # express through H, Hdot, Hddot
    a1 = Hh * aa
    a2 = (Hd + Hh ** 2) * aa
    a3 = (Hdd + 3 * Hh * Hd + Hh ** 3) * aa
    e = EN.subs(sp.Derivative(aa, (t, 3)), a3).subs(sp.Derivative(aa, (t, 2)), a2).subs(sp.Derivative(aa, t), a1)
    e = sp.expand(sp.simplify(e / aa ** 3))
    resC[nm] = {"E_N/a^3": str(e), "pure H^4 coefficient (Hdot = Hddot = 0)": str(sp.simplify(e.subs({Hd: 0, Hdd: 0})))}
    print("C", nm, resC[nm], flush=True)
out["C_quadratic_polynomials_Friedmann_constraint"] = resC

with open("v0_reduction.json", "w") as fh:
    json.dump(out, fh, indent=1)
