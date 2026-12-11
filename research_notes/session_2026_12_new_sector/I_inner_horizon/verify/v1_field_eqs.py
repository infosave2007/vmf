#!/usr/bin/env python3
"""V1: independent Euler-Lagrange derivation.  Own code; Lagrangians typed from the text of G REPORT_RU (not from g_engine2d.py).
Generic symmetric 2D metric g = [[P, Q], [Q, W]] in coordinates (x, y), areal radius R.  Background: null gauge P = W = 0, Q = -E/2
with E > 0 an off-shell rational function, R off-shell polynomial (different from the builder's background)."""
import json, time, sympy as sp
from pathlib import Path
t0 = time.time()
x, y = sp.symbols("x y")
names = ["P", "Q", "W", "R"]
J = {}
def jet(nm, i, j):
    k = (nm, i, j)
    if k not in J:
        J[k] = sp.Symbol(f"{nm}_{i}{j}")
    return J[k]
def D(e, d):
    """total derivative on jet space"""
    out = 0
    for (nm, i, j), sym in list(J.items()):
        de = sp.diff(e, sym)
        if de != 0:
            out += de * (jet(nm, i + 1, j) if d == 0 else jet(nm, i, j + 1))
    return out
for nm in names:
    for i in range(3):
        for j in range(3 - i):
            jet(nm, i, j)
P, Q, W, R = (jet(n, 0, 0) for n in names)
g = sp.Matrix([[P, Q], [Q, W]])
gi = g.inv()
det = g.det()
dg = lambda a, b, c: D(g[a, b], c)
Gam = [[[sum(gi[a, e] * (dg(e, b, c) + dg(e, c, b) - dg(b, c, e)) for e in range(2)) / 2 for c in range(2)] for b in range(2)] for a in range(2)]
# Riemann R^a_{bcd} = d_c Gam^a_{bd} - d_d Gam^a_{bc} + Gam^a_{ce} Gam^e_{bd} - Gam^a_{de} Gam^e_{bc}
def Riem(a, b, c, d):
    return D(Gam[a][b][d], c) - D(Gam[a][b][c], d) + sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(2))
Ric = sp.Matrix(2, 2, lambda b, d: sum(Riem(a, b, a, d) for a in range(2)))
Rs = sum(gi[a, b] * Ric[a, b] for a in range(2) for b in range(2))
K2 = Rs / 2
dR = [D(R, 0), D(R, 1)]
ddR = sp.Matrix(2, 2, lambda a, b: D(dR[a], b) - sum(Gam[e][a][b] * dR[e] for e in range(2)))
S = -(gi * ddR) / R
trS, detS = S.trace(), S.det()
chi = sum(gi[a, b] * dR[a] * dR[b] for a in range(2) for b in range(2))
psi = (1 - chi) / R ** 2
sq = sp.sqrt(-det)
def Lag(n):
    if n == 1:
        return sq * 2 * R ** 2 * (K2 + psi + 2 * trS)
    if n == 2:
        return sq * 2 * R ** 2 * ((4 * K2 * psi + 8 * detS) * sp.log(R) + 6 * K2 * psi + 12 * detS + 4 * psi * trS - psi ** 2)
    return -sq * R ** 2 * psi ** (n - 2) * (sp.Rational(2 * n, n - 2) * K2 * psi + sp.Rational(4 * n * (n - 1), n - 2) * detS - 4 * n * psi * trS + 2 * (2 * n - 3) * psi ** 2)

# background (off shell)
Rt = sp.Rational
r_bg = Rt(9, 5) - Rt(2, 5) * x - Rt(3, 10) * y + Rt(1, 15) * x * y - Rt(1, 20) * x ** 2 + Rt(1, 25) * y ** 2 + Rt(1, 60) * x * y ** 2
E_bg = (1 + Rt(1, 4) * x - Rt(1, 6) * y + Rt(1, 9) * x * y + Rt(1, 8) * x ** 2 + Rt(1, 12) * y ** 2) / (1 + Rt(1, 10) * y ** 2)
pt = {x: Rt(2, 7), y: Rt(-1, 5)}
bg = {"P": sp.Integer(0), "Q": -E_bg / 2, "W": sp.Integer(0), "R": r_bg}
def bgsub():
    sub = {}
    for (nm, i, j), sym in J.items():
        e = bg[nm]
        if i: e = sp.diff(e, x, i)
        if j: e = sp.diff(e, y, j)
        sub[sym] = e
    return sub

def EL(L):
    """Euler-Lagrange expressions on jet space, evaluated on the background; total derivatives taken after substitution."""
    out = {}
    need = {}
    for nm in names:
        terms = []
        for (i, j) in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]:
            terms.append(((i, j), sp.diff(L, jet(nm, i, j))))
        need[nm] = terms
    sub = bgsub()
    for nm in names:
        e = 0
        for (i, j), t in need[nm]:
            tb = t.subs(sub)
            if i: tb = sp.diff(tb, x, i)
            if j: tb = sp.diff(tb, y, j)
            e += (-1) ** (i + j) * tb
        out[nm] = sp.nsimplify(e.subs(pt))
    return out

# closed forms claimed by the builder, for h = psi^n, on the background (u = x, v = y, e^{2s} = E)
def closed(n):
    E = E_bg; rr = r_bg
    su, sv = sp.diff(E, x) / (2 * E), sp.diff(E, y) / (2 * E)
    ru, rv = sp.diff(rr, x), sp.diff(rr, y)
    ruv = sp.diff(rr, x, y)
    suv = sp.diff(sp.log(E) / 2, x, y)
    ps = (1 + 4 * ru * rv / E) / rr ** 2
    h, h1, h2 = ps ** n, n * ps ** (n - 1), n * (n - 1) * ps ** (n - 2) if n >= 2 else 0
    Duu = sp.diff(rr, x, 2) - 2 * su * ru
    Dvv = sp.diff(rr, y, 2) - 2 * sv * rv
    Guu = -(2 / rr) * h1 * Duu
    Gvv = -(2 / rr) * h1 * Dvv
    Guv = (2 / rr) * h1 * ruv + E / 2 * (3 * h - 2 * ps * h1)
    # builder's general-h angular expression (his i0 output "angular_Gthth_general_h")
    Gth = (8 * Duu * Dvv * h2 * rr ** 2 - 3 * h * rr ** 4 * E ** 2 - 4 * h1 * rr ** 4 * suv * E - 4 * h1 * rr ** 3 * ruv * E + 12 * h1 * rr ** 2 * ru * rv * E
           + 3 * h1 * rr ** 2 * E ** 2 - 8 * h2 * rr ** 2 * ruv ** 2 + 32 * h2 * rr * ru * ruv * rv + 8 * h2 * rr * ruv * E - 32 * h2 * ru ** 2 * rv ** 2
           - 16 * h2 * ru * rv * E - 2 * h2 * E ** 2) / (E ** 2 * rr ** 4)
    return {k: sp.nsimplify(val.subs(pt)) for k, val in dict(uu=Guu, vv=Gvv, uv=Guv, th=Gth).items()}, sp.nsimplify(E.subs(pt)), sp.nsimplify(rr.subs(pt))

res = {}
for n in range(1, 6):
    E_ = EL(Lag(n))
    c, Ev, rv_ = closed(n)
    # delta S = Int E_P dg_xx + E_Q dg_xy(counted once, both off-diagonals) + E_W dg_yy + E_R dR
    # expected: E^{ab} = -sqrt(-g) r^2 G^{ab} (up to overall normalisation), g^{uv} = -2/E, sqrt(-g) = E/2:
    # G^{uu} = (g^{uv})^2 G_vv = 4 G_vv/E^2 -> E_P ∝ r^2 G_vv / E ; E_Q ∝ r^2 G_uv/E (x2 for the two off-diagonal entries); E_R ∝ r E G^th_th
    out = {"E_P/(r^2 G_vv/E)": str(E_["P"] / (rv_ ** 2 * c["vv"] / Ev)), "E_W/(r^2 G_uu/E)": str(E_["W"] / (rv_ ** 2 * c["uu"] / Ev)),
           "E_Q/(r^2 G_uv/E)": str(E_["Q"] / (rv_ ** 2 * c["uv"] / Ev)), "E_R/(r E G^th_th)": str(E_["R"] / (rv_ * Ev * c["th"]))}
    res[n] = out
    print(n, out, round(time.time() - t0, 1), flush=True)
Path("v1_field_eqs.json").write_text(json.dumps(res, indent=1))
