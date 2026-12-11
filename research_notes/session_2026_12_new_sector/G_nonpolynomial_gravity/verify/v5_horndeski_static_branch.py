#!/usr/bin/env python3
"""Verifier, step 5: the static spherical sector of the Horndeski lift (own covariant Lagrangian from v2, orders n = 2, 3).
The builder's scalar current factorizes as J_n ~ (r f' - 2 f w) * ((2n-3) f (w-1)^2 - 1), w = r phi'.  He discussed only the last
factor.  Here: (a) the n = 2 Lu-Pang branch f (w-1)^2 = 1 reproduces h(psi) = 2M/r^3;  (b) the first factor
w = r f'/(2f) (common to every order) is tested: are E_N = E_f = 0 compatible at N = 1?"""
import json
import time
from pathlib import Path
import sympy as sp

T0 = time.time()
t, r, th, ph = sp.symbols("t r theta varphi", positive=True)
a2, a3 = sp.symbols("a2 a3", real=True)
Z = sp.Symbol("Z")
hZ = Z + a2 * Z ** 2 + a3 * Z ** 3
G4Z = sp.diff(hZ, Z)
G2Z = 4 * Z ** 2 * sp.diff(hZ, Z, 2) - 6 * Z * sp.diff(hZ, Z) + 6 * hZ
G3Z = -4 * Z * sp.diff(hZ, Z, 2) + 2 * sp.diff(hZ, Z)
G5Z = -4 * a2 * sp.log(-Z) - 12 * a3 * Z          # static: Z = -(d phi)^2 < 0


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
    box, tr2, tr3 = Hm.trace(), (Hm * Hm).trace(), (Hm * Hm * Hm).trace()
    Gphi = sum((gi * ein * gi)[a, b] * hess[a, b] for a in range(n) for b in range(n))
    s = lambda G: G.subs(Z, zv)
    dX = lambda G: 2 * sp.diff(G, Z)
    return (s(G2Z) - s(G3Z) * box + s(G4Z) * Rs + s(dX(G4Z)) * (box ** 2 - tr2)
            + s(G5Z) * Gphi - s(dX(G5Z)) / 6 * (box ** 3 - 3 * box * tr2 + 2 * tr3))


N = sp.Function("N", positive=True)(r)
f = sp.Function("f", positive=True)(r)
phi = sp.Function("phi")(r)
g = sp.diag(-N ** 2 * f, 1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2)
L = N * r ** 2 * horndeski(g, [t, r, th, ph], phi)
L = L.subs(th, sp.pi / 2)          # Lagrangian density / sin(theta) does not depend on theta
print("L", round(time.time() - T0, 1), flush=True)


def EL(L, q):
    return sp.diff(L, q) - sp.diff(sp.diff(L, sp.diff(q, r)), r) + sp.diff(sp.diff(L, sp.diff(q, r, 2)), r, 2)


EN, Ef, Ep = EL(L, N), EL(L, f), EL(L, phi)
print("EL", round(time.time() - T0, 1), flush=True)
M = sp.Symbol("M", positive=True)
res = {}
R0 = sp.Rational(11, 2)


def ev(E, fexpr, dphiexpr, vals, order=0, par=None):
    """evaluate E at r = R0 with N = 1, f = fexpr(r), phi' = dphiexpr(r)"""
    P = sp.Function("P")(r)
    e = E.subs(N, 1).doit()
    # phi enters only through derivatives (shift symmetry): replace phi' by an explicit function
    e = e.subs(sp.Derivative(phi, (r, 4)), sp.diff(dphiexpr, r, 3)).subs(sp.Derivative(phi, (r, 3)), sp.diff(dphiexpr, r, 2))
    e = e.subs(sp.Derivative(phi, (r, 2)), sp.diff(dphiexpr, r)).subs(sp.Derivative(phi, r), dphiexpr)
    assert not e.has(phi), "phi appears undifferentiated"
    e = e.subs(f, fexpr).doit()
    if par is not None:
        e = sp.diff(e.subs(vals), par).subs(par, 0)
        return sp.N(e.subs(r, R0), 25)
    return sp.N(e.subs(vals).subs(r, R0), 25)


# (a) n = 2 (a3 = 0): Lu-Pang rule phi' = (1 -+ 1/sqrt f)/r on psi + a2 psi^2 = 2M/r^3
vals = {a2: sp.Rational(3, 10), a3: 0, M: 2}
psi_sol = (-1 + sp.sqrt(1 + 8 * a2 * M / r ** 3)) / (2 * a2)
f_sol = 1 - r ** 2 * psi_sol
fS = 1 - 2 * M / r
for sgn in (+1, -1):
    res[f"(a) n=2, w = 1 {'+' if sgn > 0 else '-'} 1/sqrt f, f from psi + a2 psi^2 = 2M/r^3: [E_N, E_f, E_phi]"] = [
        str(ev(E, f_sol, (1 + sgn / sp.sqrt(f_sol)) / r, vals)) for E in (EN, Ef, Ep)]
res["(a) scale: n=2 theory on Schwarzschild with the same rule: [E_N, E_f, E_phi]"] = [
    str(ev(E, fS, (1 - 1 / sp.sqrt(fS)) / r, vals)) for E in (EN, Ef, Ep)]
# (b) first factor of the scalar current: phi' = f'/(2f), N = 1, on Schwarzschild, linear order in each coupling
e_ = sp.Symbol("e")
for nm, vv in (("a2", {a2: e_, a3: 0, M: 2}), ("a3", {a2: 0, a3: e_, M: 2})):
    res[f"(b) phi' = f'/(2f), N = 1, Schwarzschild: d/d{nm} of [E_N, E_f, E_phi]"] = [
        str(ev(E, fS, sp.diff(fS, r) / (2 * fS), vv, par=e_)) for E in (EN, Ef, Ep)]
# (c) the scalar equation alone, mixed tower, arbitrary off-shell f: which rule solves it?
ftest = 1 - 2 * M / r + sp.Rational(1, 7) / r ** 2
valsm = {a2: sp.Rational(3, 10), a3: sp.Rational(1, 5), M: 2}
res["(c) E_phi, mixed (a2, a3), off-shell f, rule w = 1 - 1/sqrt f"] = str(ev(Ep, ftest, (1 - 1 / sp.sqrt(ftest)) / r, valsm))
res["(c) E_phi, a3 = 0, off-shell f, rule w = 1 - 1/sqrt f (must be 0)"] = str(ev(Ep, ftest, (1 - 1 / sp.sqrt(ftest)) / r, {a2: sp.Rational(3, 10), a3: 0, M: 2}))
res["(c) E_phi, a2 = 0 (n = 3 only), off-shell f, rule sqrt(3 f) (w - 1) = -1"] = str(ev(Ep, ftest, (1 - 1 / sp.sqrt(3 * ftest)) / r, {a2: 0, a3: sp.Rational(1, 5), M: 2}))
res["(c) E_phi, mixed (a2, a3), off-shell f, rule phi' = f'/(2f) (common factor: must be 0)"] = str(ev(Ep, ftest, sp.diff(ftest, r) / (2 * ftest), valsm))
res["runtime_s"] = round(time.time() - T0, 1)
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
