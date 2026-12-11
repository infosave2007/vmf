#!/usr/bin/env python3
"""Verifier, step 2: Horndeski lift of the tower, checked WITHOUT the Kobayashi-Yamaguchi-Yokoyama closed formulas
for G_T, F_T.  The covariant Horndeski Lagrangian with the builder's functions
   G4 = h'(z), G2 = 4 z^2 h'' - 6 z h' + 6 h, G3 = -4 z h'' + 2 h', dG5/dz = -2 h''/z,  z = -(d phi)^2 = 2X
(h = z + a2 z^2 + a3 z^3 + a4 z^4) is evaluated on
   (i)  ds^2 = -N(t)^2 dt^2 + a(t)^2 dx^2                 -> constraint, scalar equation, branch dphi/dt = H
   (ii) ds^2 = -dt^2 + a^2 (e^{eps q} dx^2 + e^{-eps q} dy^2 + dz^2), q(t, z) -> quadratic action of one tensor mode.
G_T and F_T are read off from the q_tt and q_zz coefficients of the linear equation and normalized with GR."""
import json
import time
from pathlib import Path

import sympy as sp

T0 = time.time()
OUT = Path(__file__).with_suffix(".json")
t, x, y, zc, eps = sp.symbols("t x y z_c epsilon", real=True)
a2, a3, a4 = sp.symbols("a2 a3 a4", real=True)
Z = sp.Symbol("Z", positive=True)
hZ = Z + a2 * Z ** 2 + a3 * Z ** 3 + a4 * Z ** 4
G4Z = sp.diff(hZ, Z)
G2Z = 4 * Z ** 2 * sp.diff(hZ, Z, 2) - 6 * Z * sp.diff(hZ, Z) + 6 * hZ
G3Z = -4 * Z * sp.diff(hZ, Z, 2) + 2 * sp.diff(hZ, Z)
G5Z = sp.integrate(sp.expand(-2 * sp.diff(hZ, Z, 2) / Z), Z)      # -4 a2 ln Z - 12 a3 Z - 12 a4 Z^2


def horndeski(g, coords, phi):
    n = 4
    gi = g.inv()
    Gam = [[[sum(gi[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b]) - sp.diff(g[b, c], coords[d]))
                 for d in range(n)) / 2 for c in range(n)] for b in range(n)] for a in range(n)]

    def riem(a, b, c, d):
        return (sp.diff(Gam[a][b][d], coords[c]) - sp.diff(Gam[a][b][c], coords[d])
                + sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(n)))
    ric = sp.Matrix(n, n, lambda b, d: sum(riem(a, b, a, d) for a in range(n)))
    Rs = sum(gi[a, b] * ric[a, b] for a in range(n) for b in range(n))
    ein = ric - g * Rs / 2
    dphi = [sp.diff(phi, c) for c in coords]
    hess = sp.Matrix(n, n, lambda a, b: sp.diff(phi, coords[a], coords[b]) - sum(Gam[e][a][b] * dphi[e] for e in range(n)))
    zv = -sum(gi[a, b] * dphi[a] * dphi[b] for a in range(n) for b in range(n))
    Hm = gi * hess
    box = Hm.trace()
    tr2 = (Hm * Hm).trace()
    tr3 = (Hm * Hm * Hm).trace()
    Gphi = sum((gi * ein * gi)[a, b] * hess[a, b] for a in range(n) for b in range(n))
    s = lambda G: G.subs(Z, zv)
    dX = lambda G: 2 * sp.diff(G, Z)          # d/dX = 2 d/dZ
    L = (s(G2Z) - s(G3Z) * box + s(G4Z) * Rs + s(dX(G4Z)) * (box ** 2 - tr2)
         + s(G5Z) * Gphi - s(dX(G5Z)) / 6 * (box ** 3 - 3 * box * tr2 + 2 * tr3))
    return L


res = {}
# ---------------------------------------------------------------- (i) background
N = sp.Function("N", positive=True)(t)
a = sp.Function("a", positive=True)(t)
phi = sp.Function("phi")(t)
g = sp.diag(-N ** 2, a ** 2, a ** 2, a ** 2)
L = N * a ** 3 * horndeski(g, [t, x, y, zc], phi)


def EL(L, q, var=t):
    return (sp.diff(L, q) - sp.diff(sp.diff(L, sp.diff(q, var)), var) + sp.diff(sp.diff(L, sp.diff(q, var, 2)), var, 2))


H, Hd, pd, pdd = sp.symbols("H Hdot phidot phiddot", real=True)


def bgsub(e):
    e = e.doit()
    e = e.subs({sp.diff(a, t, 3): sp.Symbol("a3d"), sp.diff(phi, t, 3): sp.Symbol("p3d")})
    e = e.subs({sp.diff(a, t, 2): (Hd + H ** 2) * a, sp.diff(phi, t, 2): pdd})
    e = e.subs({sp.diff(a, t): H * a, sp.diff(phi, t): pd})
    return e


EN = sp.factor(sp.simplify(bgsub(EL(L, N).subs(N, 1)) / a ** 3))
res["E_N/a^3 (N=1), general phidot"] = str(EN)
EN_branch = sp.expand(EN.subs(pd, H))
h_of = lambda q: q + a2 * q ** 2 + a3 * q ** 3 + a4 * q ** 4
res["E_N/a^3 on phidot=H"] = str(sp.factor(EN_branch))
res["E_N/a^3 on phidot=H divided by h(H^2)"] = str(sp.simplify(EN_branch / h_of(H ** 2)))
# scalar equation: shift symmetric -> E_phi = -dJ/dt ; check that phidot = H (phiddot = Hdot) solves it for any a(t)
Ephi = EL(L, phi).subs(N, 1).doit()
aS, HS = sp.symbols("aS HS", positive=True)
Ephi_b = Ephi.subs(phi, sp.Function("lna")(t))  # placeholder, replaced below
lna = sp.log(a)
Ephi_branch = sp.simplify(EL(L, phi).subs(N, 1).doit().subs(phi, lna).doit())
res["E_phi on phi = ln a (phidot = H)"] = str(Ephi_branch)
print("bg", res, round(time.time() - T0, 1), flush=True)

# ---------------------------------------------------------------- (ii) one tensor polarization
q = sp.Function("q")(t, zc)
g = sp.diag(-1, a ** 2 * sp.exp(eps * q), a ** 2 * sp.exp(-eps * q), a ** 2)
Lq = a ** 3 * horndeski(g, [t, x, y, zc], phi)
L2 = sp.diff(Lq, eps, 2).subs(eps, 0).doit() / 2
print("L2 done", round(time.time() - T0, 1), flush=True)
names = {"q0": q, "qt": sp.Derivative(q, t), "qz": sp.Derivative(q, zc), "qtt": sp.Derivative(q, (t, 2)),
         "qzz": sp.Derivative(q, (zc, 2)), "qtz": sp.Derivative(q, t, zc)}
L2s = sp.expand(L2)
L2s = L2s.subs({sp.Derivative(q, (t, 2)): sp.Symbol("qtt"), sp.Derivative(q, (zc, 2)): sp.Symbol("qzz"),
                sp.Derivative(q, t, zc): sp.Symbol("qtz"), sp.Derivative(q, zc, t): sp.Symbol("qtz")})
L2s = L2s.subs({sp.Derivative(q, t): sp.Symbol("qt"), sp.Derivative(q, zc): sp.Symbol("qz")}).subs(q, sp.Symbol("q0"))
assert not L2s.has(q)
S = {k: sp.Symbol(k) for k in names}
back = {S[k]: names[k] for k in names}
c = {k: sp.diff(L2s, S[k]).subs(back) for k in names}
Eq = (c["q0"] - sp.diff(c["qt"], t) - sp.diff(c["qz"], zc) + sp.diff(c["qtt"], t, 2) + sp.diff(c["qzz"], zc, 2)
      + sp.diff(c["qtz"], t, zc)).doit()
Eq = sp.expand(Eq)
ctt = Eq.coeff(sp.Derivative(q, (t, 2)))
czz = Eq.coeff(sp.Derivative(q, (zc, 2)))
higher = [d for d in Eq.atoms(sp.Derivative) if d.expr == q and sum(n for _, n in d.variable_count) > 2]
res["higher-derivative terms in tensor equation"] = [str(d) for d in higher]
ctt = sp.simplify(bgsub(ctt))
czz = sp.simplify(bgsub(czz))
# GR normalization: a2 = a3 = a4 = 0  ->  G_T = F_T = 2 (units 16 pi G = 1)
gr = {a2: 0, a3: 0, a4: 0}
GT = sp.simplify(2 * ctt / ctt.subs(gr))
FT = sp.simplify(2 * czz / czz.subs(gr))
res["G_T (general phidot)"] = str(sp.factor(GT))
res["F_T (general phidot)"] = str(sp.factor(FT))
GTb = sp.simplify(GT.subs({pd: H, pdd: Hd}))
FTb = sp.simplify(FT.subs({pd: H, pdd: Hd}))
hp = sp.diff(hZ, Z).subs(Z, H ** 2)
hpp = sp.diff(hZ, Z, 2).subs(Z, H ** 2)
res["G_T - 2 h'(H^2) on branch"] = str(sp.simplify(GTb - 2 * hp))
res["F_T - 2 (h' + 2 Hdot h'') on branch"] = str(sp.simplify(FTb - 2 * (hp + 2 * Hd * hpp)))
# scalar sector via E(H, phidot): Theta = (1/6) dE~/dH, Sigma = -(X dE~/dX + H/2 dE~/dH) with E~ = E_N/a^3 = -E_KYY
Et = EN
Theta = sp.diff(Et, H) / 6
Sigma = -(pd / 2 * sp.diff(Et, pd) + H / 2 * sp.diff(Et, H))
Th_b, Sg_b = sp.simplify(Theta.subs(pd, H)), sp.simplify(Sigma.subs(pd, H))
res["Theta on branch - 2 H h'"] = str(sp.simplify(Th_b - 2 * H * hp))
res["Sigma on branch + 6 H^2 h'"] = str(sp.simplify(Sg_b + 6 * H ** 2 * hp))
res["G_S = Sigma G_T^2/Theta^2 + 3 G_T on branch"] = str(sp.simplify(Sg_b * GTb ** 2 / Th_b ** 2 + 3 * GTb))
res["note"] = ("Theta and Sigma use the KYY identities Theta = -(1/6) dE/dH, Sigma = X dE/dX + (H/2) dE/dH (from memory), "
               "with E computed here from the covariant Lagrangian; G_T, F_T are from the explicit second-order expansion.")
res["runtime_s"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
