#!/usr/bin/env python3
"""G step 2: the 4D scalar-tensor (Horndeski) realization of the tower and its perturbative health.

Theory = coefficient of p^1 of the Lovelock tower reduced on ds^2_(4+p) = g_4 + e^{2 phi} dy_p^2 (flat internal space),
i.e. the all-order generalization of the 'regularized 4D Einstein-Gauss-Bonnet' scalar-tensor theory (n = 2).

1. FLRW minisuperspace of the order-n term from the engine; Friedmann constraint; scalar equation.
2. Horndeski functions G2..G5 of order n fixed by matching the constraint (4 monomials <-> 4 coefficients); independent
   checks: (a) the phi-equation on FLRW, (b) the full static spherical reduced action (arbitrary N, f, phi), n = 2, 3.
3. closed formula for all n, resummation for the towers GH and GC.
4. tensor perturbations: G_T, F_T on the branch dphi/dt = H; scalar kinetic coefficient G_S (strong coupling).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import sympy as sp

from g_engine import euler_lagrange, flrw_curvatures, lovelock_order_p, static_curvatures

OUT = Path(__file__).with_suffix(".json")
res = {}
T0 = time.time()
t, r, th, ph = sp.symbols("t r theta varphi", positive=True)
X = sp.Symbol("X", positive=True)


# ---------------------------------------------------------------- covariant Horndeski Lagrangian on a given metric
def horndeski_lagrangian(g, coords, phi, G2, G3, G4, G5, vol):
    """sqrt(-g) * (L2 + L3 + L4 + L5), Kobayashi-Yamaguchi-Yokoyama conventions, X = -(1/2) (d phi)^2.
    G_i are sympy expressions in the symbol X (shift-symmetric)."""
    n = 4
    gi = g.inv()
    Gam = [[[sum(gi[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b]) - sp.diff(g[b, c], coords[d]))
                 for d in range(n)) / 2 for c in range(n)] for b in range(n)] for a in range(n)]

    def Riem(a, b, c, d):
        return (sp.diff(Gam[a][b][d], coords[c]) - sp.diff(Gam[a][b][c], coords[d])
                + sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(n)))
    Ric = sp.Matrix(n, n, lambda b, d: sp.simplify(sum(Riem(a, b, a, d) for a in range(n))))
    Rs = sp.simplify(sum(gi[a, b] * Ric[a, b] for a in range(n) for b in range(n)))
    Ein = Ric - g * Rs / 2
    dphi = [sp.diff(phi, c) for c in coords]
    Hess = sp.Matrix(n, n, lambda a, b: sp.diff(phi, coords[a], coords[b]) - sum(Gam[e][a][b] * dphi[e] for e in range(n)))
    Xv = -sum(gi[a, b] * dphi[a] * dphi[b] for a in range(n) for b in range(n)) / 2
    Hm = gi * Hess                         # phi^mu_nu
    box = Hm.trace()
    tr2 = (Hm * Hm).trace()
    tr3 = (Hm * Hm * Hm).trace()
    GH = sum((gi * Ein * gi)[a, b] * Hess[a, b] for a in range(n) for b in range(n))
    sub = lambda G: G.subs(X, Xv)
    L = (sub(G2) - sub(G3) * box + sub(G4) * Rs + sub(sp.diff(G4, X)) * (box ** 2 - tr2)
         + sub(G5) * GH - sub(sp.diff(G5, X)) / 6 * (box ** 3 - 3 * box * tr2 + 2 * tr3))
    return vol * L, Xv


# ---------------------------------------------------------------- 1. FLRW minisuperspace of the KK tower
Nl = sp.Function("N")(t)
a = sp.Function("a")(t)
phi = sp.Function("phi")(t)
Hs, hs = sp.symbols("H h", positive=True)


def to_Hh(expr):
    """evaluate at N = 1 and express through H = a'/a, h = phi' (expression must be free of second derivatives)."""
    e = expr.subs(Nl, 1).doit()
    e = e.subs({sp.diff(a, t, 2): sp.Symbol("addot"), sp.diff(phi, t, 2): sp.Symbol("phiddot")})
    e = e.subs({sp.diff(a, t): Hs * a, sp.diff(phi, t): hs})
    return sp.simplify(e)


def kk_flrw(n):
    ext, Kee, Key, Kyy = flrw_curvatures(Nl, a, phi, t, 0)
    L0, L1 = lovelock_order_p(n, ext, Kee, Key, Kyy)
    return Nl * a ** 3 * (phi * L0 + L1) / math.factorial(2 * n - 4)     # same normalization as the static E_N = 2 (r^3 psi^n)'


res1 = {}
KK = {}
for n in (2, 3, 4, 5):
    L = kk_flrw(n)
    KK[n] = L
    EN = to_Hh(euler_lagrange(L, Nl, t))
    Ep = euler_lagrange(L, phi, t)
    # momentum: E_phi = -dP/dt with P = dL/dphi' - d/dt dL/dphi''  (plus the phi*GB piece for n = 2)
    P = sp.diff(L, sp.diff(phi, t)) - sp.diff(sp.diff(L, sp.diff(phi, t, 2)), t)
    if n == 2:
        P = P - 8 * sp.diff(a, t) ** 3 / Nl ** 3          # d/dt[8 a'^3/N^3] = N a^3 GB
    chk = sp.simplify(Ep + sp.diff(P, t))
    Pn = sp.factor(to_Hh(P))
    ENf = sp.factor(EN)
    res1[n] = {"E_N(N=1)/a^3": str(sp.factor(EN / a ** 3)), "E_N at h = H divided by a^3 H^(2n)": str(sp.simplify(EN.subs(hs, Hs) / (a ** 3 * Hs ** (2 * n)))),
               "E_phi + dP/dt": str(chk), "P(N=1)": str(Pn)}
    print("1", n, res1[n], round(time.time() - T0, 1))
res["1_KK_FLRW"] = res1
res["1_statement"] = ("scalar momentum P ~ a^3 h^(2n-4) (h - H)^3: the branch h = dphi/dt = H solves every order; the general "
                      "solution of order 2 is h = H + C/a (dark-radiation-like integration constant). On h = H the constraint is "
                      "E_N = -6 a^3 H^(2n) (GR: -6 a^3 H^2), i.e. Friedmann: h(H^2) = sum alpha_n H^(2n) = 8 pi G rho/3.")

# ---------------------------------------------------------------- 2. Horndeski functions by matching the constraint
an, bn, cn, dn = sp.symbols("a_n b_n c_n d_n")
gF = sp.diag(-Nl ** 2, a ** 2, a ** 2, a ** 2)
xs = sp.symbols("x1 x2 x3")
coordsF = [t, *xs]
coef = {}
res2 = {}
for n in (2, 3, 4, 5):
    G2 = an * X ** n
    G3 = bn * X ** (n - 1)
    G4 = cn * X ** (n - 1)
    G5 = dn * X ** (n - 2) if n >= 3 else dn * sp.log(X)
    LH, Xv = horndeski_lagrangian(gF, coordsF, phi, G2, G3, G4, G5, Nl * a ** 3)
    LH = sp.simplify(LH)
    ENH = to_Hh(euler_lagrange(LH, Nl, t))
    ENK = to_Hh(euler_lagrange(KK[n], Nl, t))
    diff = sp.expand(sp.simplify((ENH - ENK) / a ** 3))
    eqs = sp.Poly(diff, Hs, hs).coeffs()
    sol = sp.solve(eqs, [an, bn, cn, dn], dict=True)
    assert len(sol) == 1, sol
    coef[n] = sol[0]
    # check (a): phi equation and a equation identical
    LHs = LH.subs(sol[0])
    dEp = sp.simplify(euler_lagrange(LHs, phi, t) - euler_lagrange(KK[n], phi, t))
    dEa = sp.simplify(euler_lagrange(LHs, a, t) - euler_lagrange(KK[n], a, t))
    res2[n] = {"a_n": str(sol[0][an]), "b_n": str(sol[0][bn]), "c_n": str(sol[0][cn]), "d_n": str(sol[0][dn]),
               "check_E_phi_difference": str(dEp), "check_E_a_difference": str(dEa)}
    print("2", n, res2[n], round(time.time() - T0, 1))
res["2_horndeski_coefficients"] = res2

# closed formulas (read off from n = 2..5, tested on every computed order)
def closed_coeffs(n):
    return {an: 2 ** (n + 1) * (n - 1) * (2 * n - 3), bn: -2 ** n * n * (2 * n - 3), cn: 2 ** (n - 1) * n,
            dn: (-sp.Rational(2 ** (n - 1) * n * (n - 1), n - 2) if n >= 3 else -4)}


res["2_closed_formula"] = {
    "a_n": "2^(n+1) (n-1)(2n-3)", "b_n": "-2^n n (2n-3)", "c_n": "2^(n-1) n", "d_n": "-2^(n-1) n (n-1)/(n-2)  (n = 2: G5 = -4 ln X)",
    "matches_computed_orders": {n: all(sp.simplify(coef[n][s_] - closed_coeffs(n)[s_]) == 0 for s_ in (an, bn, cn, dn)) for n in coef},
    "resummed (z = 2X = -(d phi)^2, units 16 pi G = 1, h(z) = z + sum alpha_n z^n)":
        {"G2": "4 z^2 h''(z) - 6 z h'(z) + 6 h(z)", "G3": "-4 z h''(z) + 2 h'(z)", "G4": "h'(z)", "G5": "-2 Int h''(z) dz / z"},
    "n=2 is the known regularized 4D Einstein-Gauss-Bonnet theory": "G2 = 8 alpha X^2, G3 = -8 alpha X, G4 = 1 + 4 alpha X, G5 = -4 alpha ln X (sign of G3, G5 = sign convention of phi)",
}
print("2 closed", res["2_closed_formula"]["matches_computed_orders"])

# ---------------------------------------------------------------- 2b. independent check on the static reduced action
Ns = sp.Function("N")(r)
fs = sp.Function("f")(r)
phis = sp.Function("phi")(r)
gS = sp.diag(-Ns ** 2 * fs, 1 / fs, r ** 2, r ** 2 * sp.sin(th) ** 2)
res2b = {}
for n in (2, 3):
    c = coef[n]
    G2 = c[an] * X ** n
    G3 = c[bn] * X ** (n - 1)
    G4 = c[cn] * X ** (n - 1)
    G5 = c[dn] * X ** (n - 2) if n >= 3 else c[dn] * sp.log(X)
    # X = -f phi'^2/2 < 0 for a static profile: use powers of X only (n >= 3) and log(-X) equivalent for n = 2
    if n == 2:
        G5 = c[dn] * sp.log(-X)
    LH, Xv = horndeski_lagrangian(gS, [t, r, th, ph], phis, G2, G3, G4, G5, Ns * r ** 2)
    LH = sp.simplify(LH)
    ext, Kee, Key, Kyy = static_curvatures(Ns, fs, phis, r, 0)
    L0, L1 = lovelock_order_p(n, ext, Kee, Key, Kyy)
    LK = Ns * r ** 2 * (phis * L0 + L1) / math.factorial(2 * n - 4)
    out = {}
    for nm, q in (("N", Ns), ("f", fs), ("phi", phis)):
        out[f"E_{nm} difference"] = str(sp.simplify(euler_lagrange(LH, q, r) - euler_lagrange(LK, q, r)))
    res2b[n] = out
    print("2b", n, out, round(time.time() - T0, 1))
res["2b_static_check_Horndeski_vs_KK"] = res2b


# ---------------------------------------------------------------- 3./4. perturbations on FLRW, branch dphi/dt = H
z = sp.Symbol("z", positive=True)
hF = sp.Function("h")
Hd = sp.Symbol("Hdot")
G2z = 4 * z ** 2 * sp.diff(hF(z), z, 2) - 6 * z * sp.diff(hF(z), z) + 6 * hF(z)
G3z = -4 * z * sp.diff(hF(z), z, 2) + 2 * sp.diff(hF(z), z)
G4z = sp.diff(hF(z), z)
G5z_prime = -2 * sp.diff(hF(z), z, 2) / z          # dG5/dz
# X-derivatives: d/dX = 2 d/dz, X = z/2
dX = lambda G, k=1: (2 ** k) * sp.diff(G, z, k)
Xz = z / 2
G5X, G5XX, G5XXX = 2 * G5z_prime, 4 * sp.diff(G5z_prime, z), 8 * sp.diff(G5z_prime, z, 2)
Hsym, pd, pdd = sp.symbols("H phidot phiddot")
GT = 2 * (G4z - 2 * Xz * dX(G4z) - Xz * (Hsym * pd * G5X))
FT = 2 * (G4z - Xz * (pdd * G5X))
Sig = (Xz * dX(G2z) + 2 * Xz ** 2 * dX(G2z, 2) + 12 * Hsym * pd * Xz * dX(G3z) + 6 * Hsym * pd * Xz ** 2 * dX(G3z, 2)
       - 6 * Hsym ** 2 * G4z + 6 * Hsym ** 2 * (7 * Xz * dX(G4z) + 16 * Xz ** 2 * dX(G4z, 2) + 4 * Xz ** 3 * dX(G4z, 3))
       + 30 * Hsym ** 3 * pd * Xz * G5X + 26 * Hsym ** 3 * pd * Xz ** 2 * G5XX + 4 * Hsym ** 3 * pd * Xz ** 3 * G5XXX)
Tht = (-pd * Xz * dX(G3z) + 2 * Hsym * G4z - 8 * Hsym * Xz * dX(G4z) - 8 * Hsym * Xz ** 2 * dX(G4z, 2)
       - Hsym ** 2 * pd * (5 * Xz * G5X + 2 * Xz ** 2 * G5XX))
# Friedmann constraint from the same functions (KYY): E = 2 X G2X - G2 + 6 X phidot H G3X - 6 H^2 G4 + 24 H^2 X (G4X + X G4XX)
#                                                       + 2 H^3 X phidot (5 G5X + 2 X G5XX)
Econ = (2 * Xz * dX(G2z) - G2z + 6 * Xz * pd * Hsym * dX(G3z) - 6 * Hsym ** 2 * G4z + 24 * Hsym ** 2 * Xz * (dX(G4z) + Xz * dX(G4z, 2))
        + 2 * Hsym ** 3 * Xz * pd * (5 * G5X + 2 * Xz * G5XX))
branch = {pd: Hsym, pdd: Hd}
onb = lambda e: sp.simplify(e.subs(branch).subs(z, Hsym ** 2).doit()) if False else sp.simplify(e.subs(branch).doit().subs(z, Hsym ** 2))
y = sp.Symbol("y", positive=True)       # y = H^2
def on_branch(e):
    e = e.subs(branch)
    e = e.subs(Hsym, sp.sqrt(z))
    return sp.simplify(e)
GTb, FTb, Sb, Tb, Eb = (on_branch(e) for e in (GT, FT, Sig, Tht, Econ))
GS = sp.simplify(Sb / Tb ** 2 * GTb ** 2 + 3 * GTb)
res["4_perturbations_on_branch"] = {
    "G_T": str(GTb), "F_T": str(FTb), "Sigma": str(Sb), "Theta": str(Tb),
    "Friedmann constraint E (must be -6 h(H^2), sourced by -rho in units 16 pi G = 1)": str(Eb),
    "G_S = Sigma G_T^2/Theta^2 + 3 G_T": str(GS),
    "c_T^2 = F_T/G_T": str(sp.simplify(FTb / GTb)),
}
print("4", res["4_perturbations_on_branch"])

# order-by-order confirmation of G_T, G_S with the explicit coefficients (n = 2..5 summed with arbitrary alpha_n)
al = sp.symbols("alpha2:6")
hpoly = z + sum(al[i] * z ** (i + 2) for i in range(4))
chk = {}
for nm, e in (("G_T - 2h'", GTb - 2 * sp.diff(hF(z), z)), ("G_S", GS), ("E + 6h", Eb + 6 * hF(z)),
              ("F_T - 2(h' + 2 Hdot h'')", FTb - 2 * (sp.diff(hF(z), z) + 2 * Hd * sp.diff(hF(z), z, 2)))):
    chk[nm] = str(sp.simplify(e.subs(hF(z), hpoly).doit()))
res["4_checks_polynomial_h"] = chk
print("4 checks", chk)

# towers: c_T^2 along the cosmological solution.  h(H^2) = x/ell^2 (x = rho/rho_c), dx/dt = -3 H (1+w) x
x, wq = sp.symbols("x w", positive=True)
out = {}
for nm, hfun, Gx in (("GH", lambda q: q / (1 - q), x / (1 + x)), ("GC", lambda q: (1 - sp.sqrt(1 - 4 * q)) / 2, x * (1 - x))):
    q = sp.Symbol("q")                  # q = ell^2 H^2
    hq = hfun(q)
    h1, h2 = sp.diff(hq, q), sp.diff(hq, q, 2)
    # ell^2 Hdot = -(3/2)(1+w) x / h1
    cT2 = sp.simplify((1 + 2 * (-sp.Rational(3, 2) * (1 + wq) * x / h1) * h2 / h1).subs(q, Gx))
    out[nm] = {"h'(H^2) on the solution": str(sp.simplify(h1.subs(q, Gx))), "c_T^2(x, w)": str(sp.factor(cT2)),
               "c_T^2 radiation": str(sp.factor(cT2.subs(wq, sp.Rational(1, 3)))), "c_T^2 dust": str(sp.factor(cT2.subs(wq, 0)))}
res["4_towers_tensor_speed"] = out
res["4_towers_note"] = ("GC: the formula with the principal sheet of sqrt is valid for x < 1/2 only; at x = 1/2 (H^2 maximal) h' = 1/(1-2x) "
                        "diverges and for 1/2 < x < 1 the solution lives on the second sheet h = (1 + sqrt(1-4q))/2 where h' = 1/(1-2x) < 0: "
                        "G_T = 2h' < 0 (tensor ghost) between rho_c/2 and the bounce.")
print("4 towers", out)
res["runtime_s"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1, default=str))
print("written", OUT)
