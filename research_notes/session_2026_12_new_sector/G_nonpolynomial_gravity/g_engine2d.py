#!/usr/bin/env python3
"""Candidate G: 2D reduced (spherical) theory.  Fields: 2D metric gamma = [[-A, B], [B, C]] in coordinates (x0, x1)
and the areal radius R(x0, x1).  Order-n regularized, normalized Lagrangian (derived and checked in g1):

  L_1 = sqrt(-gamma) 2 R^2 (K2 + psi + 2 trS)                         (= sqrt(-g_4) R_4 / sin(theta))
  L_n = sqrt(-gamma) d/dp|_{p=0} { R^(2+p) ff(2+p, 2n-2) [2n K2 psi^(n-1) + 4n(n-1) detS psi^(n-2)
                                   + 2n (p-2n+4) trS psi^(n-1) + (p-2n+4)(p-2n+3) psi^n] } / (2n-4)!
  K2 = Gaussian curvature of gamma (dS2 positive), psi = (1 - (dR)^2)/R^2, S^a_b = -nabla^a nabla_b R / R.

Action: S = (1/16 pi G) Int d^2x 4 pi [L_1 + sum_n alpha_n L_n] + S_matter.
Euler-Lagrange expressions are evaluated on a background given by expressions for (A, B, C, R) and two total-derivative
operators D0, D1 (so that backgrounds defined implicitly, e.g. LTB, can be used)."""
from __future__ import annotations

import math

import sympy as sp

names = ["A", "B", "C", "R"]
sufs = ["", "_0", "_1", "_00", "_01", "_11"]
jet = {q + s: sp.Symbol(q + s) for q in names for s in sufs}
K2s, pss, trSs, detSs, psym = sp.symbols("K2 psi_ trS detS p")


def _d(q, *idx):
    s = "".join(str(i) for i in sorted(idx))
    return jet[q + ("_" + s if s else "")]


gam = sp.Matrix([[-jet["A"], jet["B"]], [jet["B"], jet["C"]]])
detg = gam.det()
gi = gam.inv()
_comp = {(0, 0): ("A", -1), (0, 1): ("B", 1), (1, 0): ("B", 1), (1, 1): ("C", 1)}
_dg = lambda a, b, c: _comp[(a, b)][1] * _d(_comp[(a, b)][0], c)
_ddg = lambda a, b, c, e: _comp[(a, b)][1] * _d(_comp[(a, b)][0], c, e)
Gam = [[[sum(gi[a, e] * (_dg(e, b, c) + _dg(e, c, b) - _dg(b, c, e)) for e in range(2)) / 2 for c in range(2)]
        for b in range(2)] for a in range(2)]
_R0101 = (sp.Rational(1, 2) * (_ddg(0, 1, 1, 0) + _ddg(1, 0, 0, 1) - _ddg(0, 0, 1, 1) - _ddg(1, 1, 0, 0))
          + sum(gam[e, f_] * (Gam[e][1][0] * Gam[f_][0][1] - Gam[e][1][1] * Gam[f_][0][0]) for e in range(2) for f_ in range(2)))
K2_expr = sp.simplify(_R0101 / detg)
_dR = [_d("R", 0), _d("R", 1)]
_ddR = [[_d("R", a, b) - sum(Gam[e][a][b] * _dR[e] for e in range(2)) for b in range(2)] for a in range(2)]
_S = sp.Matrix(2, 2, lambda a, b: -sum(gi[a, c] * _ddR[c][b] for c in range(2)) / jet["R"])
trS_expr = sp.simplify(_S.trace())
detS_expr = sp.simplify(_S.det())
psi_expr = sp.simplify((1 - sum(gi[a, b] * _dR[a] * _dR[b] for a in range(2) for b in range(2))) / jet["R"] ** 2)
sqrtg = sp.sqrt(-detg)


def L_density(n):
    P = 2 + psym
    Ln = sp.ff(P, 2 * n - 2) * (2 * n * K2s * pss ** (n - 1) + (4 * n * (n - 1) * detSs * pss ** (n - 2) if n >= 2 else 0)
                                + 2 * n * (P - 2 * n + 2) * trSs * pss ** (n - 1) + (P - 2 * n + 2) * (P - 2 * n + 1) * pss ** n)
    dens = jet["R"] ** (2 + psym) * Ln
    core = dens.subs(psym, 0) if n == 1 else sp.diff(dens, psym).subs(psym, 0) / math.factorial(2 * n - 4)
    return sqrtg * core.subs({K2s: K2_expr, pss: psi_expr, trSs: trS_expr, detSs: detS_expr})


def euler_lagrange_2d(n, bg, D0, D1, simp=sp.simplify):
    """bg: dict name -> expression for A, B, C, R.  D0, D1: total derivative operators acting on expressions."""
    L = L_density(n)
    sub = {}
    for q in names:
        F = bg[q]
        F0, F1 = D0(F), D1(F)
        sub[jet[q]] = F
        sub[jet[q + "_0"]] = F0
        sub[jet[q + "_1"]] = F1
        sub[jet[q + "_00"]] = D0(F0)
        sub[jet[q + "_01"]] = D1(F0)
        sub[jet[q + "_11"]] = D1(F1)
    ev = lambda e: e.subs(sub, simultaneous=True)
    out = {}
    for q in names:
        e = ev(sp.diff(L, jet[q]))
        e -= D0(ev(sp.diff(L, jet[q + "_0"]))) + D1(ev(sp.diff(L, jet[q + "_1"])))
        e += D0(D0(ev(sp.diff(L, jet[q + "_00"])))) + D1(D0(ev(sp.diff(L, jet[q + "_01"])))) + D1(D1(ev(sp.diff(L, jet[q + "_11"]))))
        out[q] = simp(e)
    return out
