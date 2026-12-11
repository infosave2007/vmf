#!/usr/bin/env python3
"""Verifier: closes the loophole 'the tests are only pointwise'.
A pointwise non-quadratic eps^2 coefficient Q[h] could still give a quadratic ACTION if Q = (quadratic form) + (null
Lagrangian = total divergence).  Known theorem (Anderson-Duchamp 1980; Ball-Currie-Olver 1981; Olver 1983; cited from
memory, not re-read): a null Lagrangian of order n is a POLYNOMIAL in the n-th derivatives of the field.  Test: scale
only the second-derivative part of the perturbation jet, h(s) = (h, dh, s*ddh), and look at the dependence on s.
 (b) FLRW x = 0.3: Q(s) of the Hayward Lagrangian (action B) - exact finite differences in s (a polynomial of degree d has
     vanishing (d+1)-th difference).
 (c) Hayward exterior r = 3GM: limit value L0(s): bounded and non-constant => not a polynomial in s.
 (a) Minkowski is settled analytically in v1 (log coefficient -6 omega1^2 <= 0 on vacuum waves)."""
from __future__ import annotations

import json
import math
import random
from fractions import Fraction as Fr

import sympy as sp

import v_engine as V

V.CAP = 6
out = {"script": "v6_not_null_lagrangian.py"}


def scale_dd(h, s):
    g0, g1, g2 = h
    return g0, g1, [[[[x * s for x in r3] for r3 in r2] for r2 in r1] for r1 in g2]


# ---------------------------------------------------------------- (b) FLRW, x = 0.3, tau = H t
x = Fr(3, 10)
H2 = x / (1 + x)
Hd = -2 * x / (1 + x) ** 2
bg = V.zero_jet()
bg[0][0][0] = -1 / H2
for i in (1, 2, 3):
    bg[0][i][i] = Fr(1)
    bg[1][i][i][0] = Fr(2)
    bg[2][i][i][0][0] = 2 * (1 + (Hd + H2) / H2)
rng = random.Random(1234)
h = V.rand_jet(rng)
lam = math.log(float((1 - H2) / H2))
La2, Lb2, Z3q = [], [], []
S = list(range(1, 13))
for s in S:
    inv = V.invariants(bg, scale_dd(h, Fr(s)))
    bl = V.blocks(inv)
    La, Lb, P0 = V.hayward_parts(bl)
    assert P0 == H2
    La2.append(La.coef(2))
    Lb2.append(Lb.coef(2))
    pol, rat = V.Z3_density(inv)
    Z3q.append((pol + rat).coef(2))
    print("flrw s =", s, float(La2[-1]) + lam * float(Lb2[-1]), flush=True)


def diffs(v):
    res = {}
    cur = list(v)
    k = 0
    while len(cur) > 1:
        cur = [b - a for a, b in zip(cur[:-1], cur[1:])]
        k += 1
        res[k] = cur[0]
    return res


dA, dB, dZ = diffs(La2), diffs(Lb2), diffs(Z3q)
out["b_FLRW_x=0.3"] = {
    "Q(s) of L_hayward, s = 1..12": [float(a) + lam * float(b) for a, b in zip(La2, Lb2)],
    "k-th finite difference of the rational part La_2 (exact, as float)": {k: float(v) for k, v in dA.items()},
    "k-th finite difference of the log-coefficient part Lb_2": {k: float(v) for k, v in dB.items()},
    "all differences up to order 11 nonzero (La_2)": all(v != 0 for v in dA.values()),
    "control: Z_3 of action A (generic quadratic form): differences of order >= 3 (must vanish exactly)": {k: str(v) for k, v in dZ.items() if k >= 3},
}
print(json.dumps(out["b_FLRW_x=0.3"], indent=1), flush=True)

# ---------------------------------------------------------------- (c) Hayward exterior, r = 3GM
M = Fr(1476625, 220170)
t, r, th, ph = sp.symbols("t r theta phi")
Ms = sp.Rational(M.numerator, M.denominator)
fH = 1 - 2 * Ms * r ** 2 / (r ** 3 + 2 * Ms)
r0 = 3 * M
g = sp.diag(-fH, 1 / fH, r ** 2, r ** 2 * sp.cos(th) ** 2)
bgH = V.jet_from_functions(g, {t: sp.Integer(0), r: sp.Rational(r0.numerator, r0.denominator), th: sp.Integer(0), ph: sp.Integer(0)})
rr = sp.Rational(r0.numerator, r0.denominator)
psi = float(((1 - fH) / r ** 2).subs(r, rr))
rows = {}
for fam, mask, coords in (("generic", None, (0, 1, 2, 3)), ("axial", lambda a, b: (a, b) in ((0, 3), (1, 3)), (0, 1, 2))):
    hh = V.rand_jet(random.Random(99), mask=mask, coords=coords)
    vals = {}
    for s in (0, 1, 10, 100, 1000, 10 ** 4, 10 ** 6):
        inv = V.invariants(bgH, scale_dd(hh, Fr(s)))
        bl = V.blocks(inv)
        La, Lb, P0 = V.hayward_parts(bl)
        vals[str(s)] = {"lifted psi / psi": float(P0) / psi, "L_hayward limit": float(La.coef(0)) + math.log(abs(float((1 - P0) / P0))) * float(Lb.coef(0))}
    rows[fam] = vals
out["c_Hayward_3GM_limit_value_vs_scale_of_second_derivatives"] = rows
print(json.dumps(rows, indent=1))
with open("v6_not_null_lagrangian.json", "w") as fh:
    json.dump(out, fh, indent=1)
