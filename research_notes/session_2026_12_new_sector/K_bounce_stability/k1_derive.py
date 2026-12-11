#!/usr/bin/env python3
"""K step 1: own re-derivation of the spherical field equations of the 2D tower in comoving (cosmological) form.

Nothing is imported from other directories.  The Lagrangians L_1, L_2 (with ln R), L_n (n >= 3) are typed from the
text of the G report.  Fields (N, b, Lam, R)(t, x), gamma = -N^2 dt^2 + Lam^2 (dx + b dt)^2, shift b = 0 on the
background.  Background: generic polynomials with rational coefficients, OFF SHELL (no field equation used).

Claims checked exactly (rational arithmetic; for n = 2 the ln R terms are checked to 40 digits):
  with h(psi) = sum c_n psi^n, psi = (1 - (grad R)^2)/R^2, K2 = Gaussian curvature of gamma,
     calG_ab := -(2/R) h' (nabla_a nabla_b R - gamma_ab box R) - gamma_ab (3 h - 2 psi h'),
     calT := gamma^ab calG_ab,   calD := det(gamma^{-1} calG),
     calP := -h' K2 - (3h - 2 psi h')/2 + (1 - 3 h h''/h'^2)(calT/2 + 3h/2) - h'' calD/(2 h'^2),
  the Euler-Lagrange expressions E_q = delta(sqrt(-gamma) L)/delta q satisfy
     E_N   =  2 Lam R^2 calG_tt/N^2          (energy constraint,   = 16 pi G Lam R^2 rho)
     E_b   =  2 (Lam/N) R^2 calG_tx          (momentum constraint, = 0 for a comoving fluid)
     E_Lam = -2 N R^2 calG_xx/Lam^2          (radial equation,     = -16 pi G N R^2 p)
     E_R   = -4 N Lam R calP                 (angular equation,    = -32 pi G N Lam R p_perp)
  The last line is the statement that the Gaussian curvature K2 is ALGEBRAIC in (psi, T_ab, p_perp):
     K2 = -eps2 calP - F/2 + F' eps2 calT/2 + (3/2) F' h eps2 + eps2 (eps2)'/2 calD,  eps2 = 1/h', F = (3h - 2 psi h')/h'.
  For GH and a perfect fluid (calT = 3(y-x), calD = -9xy, calP = 3y in units ell = 1, 8 pi G rho_c/3 = 1):
     K2 = s(1-9s+9s^2) + (3/2) eps^2 [(1-6s)(y-x) - 2y] + 9 eps^3 x y,  eps = 1 - psi, s = psi.
Second part: algebra of the comoving system (Misner-Sharp form) and the linear growth rate of q = u/x.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import sympy as sp

T0 = time.time()
OUT = Path(__file__).with_suffix(".json")
res: dict = {}

t, x = sp.symbols("t x", real=True)
FIELDS = ["N", "b", "Lam", "R"]
SUF = ["", "t", "x", "tt", "tx", "xx"]
J = {q: {s: sp.Symbol(f"{q}_{s}" if s else q) for s in SUF} for q in FIELDS}


def Dtot(expr, v):
    tot = 0
    for q in FIELDS:
        tot += sp.diff(expr, J[q][""]) * J[q][v]
        tot += sp.diff(expr, J[q]["t"]) * J[q]["tt" if v == "t" else "tx"]
        tot += sp.diff(expr, J[q]["x"]) * J[q]["tx" if v == "t" else "xx"]
    return tot


Nn, bb, Lm, Rr = (J[q][""] for q in FIELDS)
g = sp.Matrix([[-Nn ** 2 + Lm ** 2 * bb ** 2, Lm ** 2 * bb], [Lm ** 2 * bb, Lm ** 2]])
gi = g.inv()
X = ["t", "x"]
Gam = [[[sum(gi[a, d] * (Dtot(g[d, c1], X[c2]) + Dtot(g[d, c2], X[c1]) - Dtot(g[c1, c2], X[d])) for d in range(2)) / 2
         for c2 in range(2)] for c1 in range(2)] for a in range(2)]


def riem_up(a, c1, c2, d):
    return (Dtot(Gam[a][c1][d], X[c2]) - Dtot(Gam[a][c1][c2], X[d])
            + sum(Gam[a][c2][e] * Gam[e][c1][d] - Gam[a][d][e] * Gam[e][c1][c2] for e in range(2)))


R0101 = sum(g[0, a] * riem_up(a, 1, 0, 1) for a in range(2))
K2 = R0101 / g.det()
dR = [J["R"]["t"], J["R"]["x"]]
ddR = [[J["R"]["tt"], J["R"]["tx"]], [J["R"]["tx"], J["R"]["xx"]]]
hess = sp.Matrix(2, 2, lambda a, c: ddR[a][c] - sum(Gam[e][a][c] * dR[e] for e in range(2)))
Smat = -(gi * hess) / Rr
trS, detS = Smat.trace(), Smat.det()
psi_j = (1 - sum(gi[a, c] * dR[a] * dR[c] for a in range(2) for c in range(2))) / Rr ** 2
boxR = sum(gi[a, c] * hess[a, c] for a in range(2) for c in range(2))
sq = Nn * Lm


def Lscal(n):
    if n == 1:
        return 2 * Rr ** 2 * (K2 + psi_j + 2 * trS)
    if n == 2:
        return 2 * Rr ** 2 * ((4 * K2 * psi_j + 8 * detS) * sp.log(Rr) + 6 * K2 * psi_j + 12 * detS + 4 * psi_j * trS - psi_j ** 2)
    return -Rr ** 2 * psi_j ** (n - 2) * (sp.Rational(2 * n, n - 2) * K2 * psi_j + sp.Rational(4 * n * (n - 1), n - 2) * detS
                                           - 4 * n * psi_j * trS + 2 * (2 * n - 3) * psi_j ** 2)


# self test of the sign of K2 on dS_2
sub_dS = {}
for q, e in (("N", sp.Integer(1)), ("b", sp.Integer(0)), ("Lam", sp.cosh(t)), ("R", sp.Integer(1))):
    for s in SUF:
        sub_dS[J[q][s]] = sp.diff(e, *[{"t": t, "x": x}[c] for c in s]) if s else e
assert sp.simplify(K2.subs(sub_dS) - 1) == 0
res["selftest_K2_dS2"] = 1

# generic off-shell backgrounds (two different ones), shift b = 0 on the background
BGS = {
    "bgA": {"N": 1 + t / 3 + x / 5 + t * x / 7 + x ** 2 / 11, "b": sp.Integer(0),
            "Lam": 2 + t / 2 - x / 3 + t ** 2 / 5 + x * t / 4 + x ** 3 / 13,
            "R": 1 + x + t / 2 + x ** 2 / 7 - t ** 2 / 3 + t * x / 9},
    "bgB": {"N": sp.Rational(3, 2) - t / 4 + x ** 2 / 6 + t ** 2 * x / 5, "b": sp.Integer(0),
            "Lam": 1 + t / 5 + x / 2 + t * x / 3 - x ** 2 / 9,
            "R": 2 + x / 3 - t / 7 + x * t / 2 + x ** 3 / 5 + t ** 2 / 4},
}
PTS = [{t: sp.Rational(1, 3), x: sp.Rational(2, 5)}, {t: sp.Rational(-1, 4), x: sp.Rational(3, 7)}]


def jets(bg):
    sub = {}
    for q in FIELDS:
        for s in SUF:
            sub[J[q][s]] = sp.diff(bg[q], *[{"t": t, "x": x}[c] for c in s]) if s else bg[q]
    return sub


def EL(Ld, sub):
    out = {}
    for q in FIELDS:
        mom = {s: sp.diff(Ld, J[q][s]).subs(sub, simultaneous=True) for s in SUF}
        out[q] = (mom[""] - sp.diff(mom["t"], t) - sp.diff(mom["x"], x)
                  + sp.diff(mom["tt"], t, 2) + sp.diff(mom["tx"], t, x) + sp.diff(mom["xx"], x, 2))
    return out


def claims(coeffs, sub):
    """coeffs: dict n -> c_n.  Returns the four claimed right-hand sides as functions of (t, x)."""
    P = psi_j
    h = sum(c * P ** n for n, c in coeffs.items())
    h1 = sum(c * n * P ** (n - 1) for n, c in coeffs.items())
    h2 = sum(c * n * (n - 1) * P ** (n - 2) for n, c in coeffs.items() if n >= 2)
    calG = sp.Matrix(2, 2, lambda a, c: -(2 / Rr) * h1 * (hess[a, c] - g[a, c] * boxR) - g[a, c] * (3 * h - 2 * P * h1))
    mixed = gi * calG
    calT = mixed.trace()
    calD = mixed.det()
    calP = -h1 * K2 - (3 * h - 2 * P * h1) / 2 + (1 - 3 * h * h2 / h1 ** 2) * (calT / 2 + 3 * h / 2) - h2 * calD / (2 * h1 ** 2)
    c = {"N": 2 * Lm * Rr ** 2 * calG[0, 0] / Nn ** 2, "b": 2 * (Lm / Nn) * Rr ** 2 * calG[0, 1],
         "Lam": -2 * Nn * Rr ** 2 * calG[1, 1] / Lm ** 2, "R": -4 * Nn * Lm * Rr * calP}
    return {q: e.subs(sub, simultaneous=True) for q, e in c.items()}


TOWERS = {"n=1": {1: 1}, "n=2": {2: 1}, "n=3": {3: 1}, "n=4": {4: 1},
          "mixed psi + psi^2/3 + psi^3/5": {1: 1, 2: sp.Rational(1, 3), 3: sp.Rational(1, 5)}}
tab = {}
worst = 0.0
all_ok = True
for bname, bg in BGS.items():
    sub = jets(bg)
    for tname, co in TOWERS.items():
        Ld = sq * sum(c * Lscal(n) for n, c in co.items())
        E = EL(Ld, sub)
        C = claims(co, sub)
        for ip, pt in enumerate(PTS):
            for q in FIELDS:
                ev = E[q].subs(pt)
                cv = C[q].subs(pt)
                d = sp.nsimplify(sp.simplify(ev - cv))
                dv = abs(sp.N(ev - cv, 40))
                sc = abs(sp.N(ev, 40)) + abs(sp.N(cv, 40))
                exact = (d == 0)
                tab[f"{bname} | {tname} | pt{ip} | E_{q}"] = {"E": str(sp.N(ev, 12)), "claim": str(sp.N(cv, 12)),
                                                             "abs_diff": float(dv), "exact_zero": bool(exact)}
                worst = max(worst, float(dv / sc) if sc > 0 else float(dv))
                all_ok &= bool(dv < sp.Float("1e-30") * (1 + sc))
        print(bname, tname, "done", round(time.time() - T0, 1), "s  worst rel", worst, flush=True)
res["EL_vs_closed_forms"] = tab
res["EL_all_match"] = bool(all_ok)
res["EL_worst_relative_difference"] = worst

# ------------------------------------------------------------------ GH perfect fluid: algebraic K2 and Kretschmann
u, xx, y = sp.symbols("u x y", positive=True)
psi = sp.Symbol("psi")
hGH = psi / (1 - psi)
h1, h2 = sp.diff(hGH, psi), sp.diff(hGH, psi, 2)
eps2 = 1 / h1
F = (3 * hGH - 2 * psi * h1) / h1
calT, calD, calP = 3 * (y - xx), -9 * xx * y, 3 * y          # 8 pi G rho = 3 x, 8 pi G p = 3 y  (ell = 1)
K2_GH = sp.simplify(-eps2 * calP - F / 2 + sp.diff(F, psi) * eps2 * calT / 2 + sp.Rational(3, 2) * sp.diff(F, psi) * hGH * eps2
                    + eps2 * sp.diff(eps2, psi) / 2 * calD)
s_, eps = psi, 1 - psi
K2_claim = s_ * (1 - 9 * s_ + 9 * s_ ** 2) + sp.Rational(3, 2) * eps ** 2 * ((1 - 6 * s_) * (y - xx) - 2 * y) + 9 * eps ** 3 * xx * y
res["GH_K2_formula_residual"] = str(sp.simplify(K2_GH - K2_claim))
assert sp.simplify(K2_GH - K2_claim) == 0
# box r / r and trace-free part
B = s_ * (3 * eps - 2) + sp.Rational(3, 2) * eps ** 2 * (y - xx)
Kret = 4 * K2_claim ** 2 + 9 * eps ** 4 * (xx + y) ** 2 + 4 * B ** 2 + 4 * s_ ** 2
# homogeneous check against 12[(addot/a)^2 + psi^2], x = u, y = w x, psi = x/(1+x)
w = sp.Symbol("w")
hom = {psi: xx / (1 + xx), y: w * xx}
add = xx * (2 * xx - 1 - 3 * w) / (2 * (1 + xx) ** 2)
res["homogeneous_K2_minus_addot_over_a"] = str(sp.simplify(K2_claim.subs(hom) - add))
res["homogeneous_Kretschmann_minus_12(addot^2+psi^2)"] = str(sp.simplify(Kret.subs(hom) - 12 * (add ** 2 + (xx / (1 + xx)) ** 2)))
assert sp.simplify(K2_claim.subs(hom) - add) == 0
assert sp.simplify(Kret.subs(hom) - 12 * (add ** 2 + (xx / (1 + xx)) ** 2)) == 0
res["dS_limit_Kretschmann"] = str(sp.limit(Kret.subs(hom).subs(w, sp.Rational(1, 3)), xx, sp.oo))
num24 = sp.factor(sp.together(24 - Kret.subs(hom).subs(w, sp.Rational(1, 3))))
res["24_minus_K_radiation_factored"] = str(num24)

# flux-flux term for two null fluxes: calD = -(8 pi G)^2 4 e^{-4 sigma} T_uu T_vv, K2 = 4 e^{-2 sigma} sigma_uv
# -> sigma_uv term = eps2 (eps2)'/2 * calD * e^{2 sigma}/4 = 64 pi^2 G^2 ell^2 eps^3 e^{-2 sigma} T_uu T_vv
c_ff = sp.simplify(eps2 * sp.diff(eps2, psi) / 2 * (-4 * 64) / 4 / (1 - psi) ** 3)     # coefficient of pi^2 G^2 eps^3 e^{-2s} Tuu Tvv
res["flux_flux_coefficient_in_sigma_uv (task I has 64)"] = str(c_ff)
assert c_ff == 64

# ------------------------------------------------------------------ comoving system (Misner-Sharp form) and growth of q
# du/dt = -3 N H_r (u + w x);  dx/dt = -(1+w) N x (H_par + 2 H_r);  momentum constraint: H_par - H_r = dH_r/dln r;
# H_r^2 = s(u) - kappa;  x = u + (1/3) du/dln r.   Linearise about q = u/x = 1 with kappa-gradient neglected:
qq, e_ = sp.symbols("q epsilon", positive=True)
# (H_par - H_r)/H_r = (1/(2 H_r^2)) ds/dln r = (1/(2 s)) eps^2 u * 3 (1/q - 1) = (3 eps/2)(1/q - 1)
dlnq_dN = (1 + w) * sp.Rational(3, 2) * e_ * (1 / qq - 1) + 3 * w * (1 - 1 / qq)
lam = sp.simplify(sp.diff(dlnq_dN, qq).subs(qq, 1))           # d(q-1)/dN = lam (q-1), N = e-folds of expansion
res["growth_rate_of_q_minus_1_per_efold_of_expansion"] = str(sp.factor(lam)) + "   with epsilon = 1/(1+x)"
lam_x = sp.simplify(lam.subs(e_, 1 / (1 + xx)))
res["growth_rate_radiation"] = str(sp.simplify(lam_x.subs(w, sp.Rational(1, 3))))
res["growth_rate_stiff"] = str(sp.simplify(lam_x.subs(w, 1)))
res["growth_rate_GR_limit (x -> 0)"] = str(sp.simplify(lam_x.subs(xx, 0)))
# integrated factor from the bounce to x = 1 for radiation: exp( int_1^xb lam dx/(4x) )
xb = sp.Symbol("x_b", positive=True)
Gfac = sp.simplify(sp.exp(sp.integrate(lam_x.subs(w, sp.Rational(1, 3)) / (4 * xx), (xx, 1, xb))))
res["growth_factor_bounce_to_x=1_radiation (curvature term near the bounce neglected)"] = str(Gfac)
res["growth_factor_values"] = {f"x_b={v:g}": float(Gfac.subs(xb, v)) for v in (10, 1e2, 1e3, 1e4, 1e6, 1e8, 1e45, 1e48)}
res["seconds"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "EL_vs_closed_forms"}, indent=1))
