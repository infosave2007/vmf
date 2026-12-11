#!/usr/bin/env python3
"""Verifier step 1: signs and factors (independent code, different charts and a different route than the builder).

Route: GB is computed from the Weyl decomposition GB = C^2 - 2 Ric^2 + (2/3) R^2 as well as directly, in charts
the builder did not use (static de Sitter patch, Painleve-Gullstrand Schwarzschild, FLRW with lapse and spatial
curvature, static fluid sphere in the (nu, lambda) chart with the field equations imposed numerically).
"""
import json
from pathlib import Path
import sympy as sp

res = {}


def riemann_all(g, X):
    n = len(X)
    gi = g.inv()
    Gam = [[[sp.simplify(sum(gi[a, d] * (g[d, b].diff(X[c]) + g[d, c].diff(X[b]) - g[b, c].diff(X[d])) for d in range(n)) / 2)
             for c in range(n)] for b in range(n)] for a in range(n)]
    R = sp.MutableDenseNDimArray.zeros(n, n, n, n)  # R^a_{bcd}
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(c + 1, n):
                    e = Gam[a][b][d].diff(X[c]) - Gam[a][b][c].diff(X[d]) + sum(Gam[a][c][k] * Gam[k][b][d] - Gam[a][d][k] * Gam[k][b][c] for k in range(n))
                    e = sp.simplify(e)
                    R[a, b, c, d] = e
                    R[a, b, d, c] = -e
    Rdn = sp.MutableDenseNDimArray.zeros(n, n, n, n)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    Rdn[a, b, c, d] = sum(g[a, k] * R[k, b, c, d] for k in range(n))
    Rupall = sp.MutableDenseNDimArray.zeros(n, n, n, n)  # all indices up
    # raise b, c, d of R^a_{bcd}
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    Rupall[a, b, c, d] = sum(gi[b, k] * gi[c, l] * gi[d, m] * R[a, k, l, m] for k in range(n) for l in range(n) for m in range(n))
    Ric = sp.Matrix(n, n, lambda b, d: sum(R[a, b, a, d] for a in range(n)))
    Rs = sum(gi[b, d] * Ric[b, d] for b in range(n) for d in range(n))
    Ricup = gi * Ric * gi
    K = sum(Rdn[a, b, c, d] * Rupall[a, b, c, d] for a in range(n) for b in range(n) for c in range(n) for d in range(n))
    Ric2 = sum(Ric[a, b] * Ricup[a, b] for a in range(n) for b in range(n))
    GB = sp.simplify(Rs ** 2 - 4 * Ric2 + K)
    return GB, sp.simplify(K), sp.simplify(Ric2), sp.simplify(Rs)


t, r, th, ph = sp.symbols("t r theta phi", real=True)
ell, M = sp.symbols("ell M", positive=True)

# (a) de Sitter, static patch (builder used the flat slicing)
A = 1 - r ** 2 / ell ** 2
GB, K, R2, Rs = riemann_all(sp.diag(-A, 1 / A, r ** 2, r ** 2 * sp.sin(th) ** 2), [t, r, th, ph])
res["GB_dS_static_patch"] = str(GB)
res["R_dS"] = str(Rs)
assert sp.simplify(GB - 24 / ell ** 4) == 0 and sp.simplify(Rs - 12 / ell ** 2) == 0

# (b) Schwarzschild in Painleve-Gullstrand (non-diagonal chart, regular through the horizon)
v = sp.sqrt(2 * M / r)
gPG = sp.Matrix([[-(1 - v ** 2), v, 0, 0], [v, 1, 0, 0], [0, 0, r ** 2, 0], [0, 0, 0, r ** 2 * sp.sin(th) ** 2]])
GB, K, R2, Rs = riemann_all(gPG, [t, r, th, ph])
res["GB_Schw_PG"] = str(GB)
assert sp.simplify(GB - 48 * M ** 2 / r ** 6) == 0 and R2 == 0
u = ell ** 2 * 2 * M / r ** 3
res["ell^4 GB/12 == u^2 (Schwarzschild)"] = bool(sp.simplify(ell ** 4 * GB / 12 - u ** 2) == 0)

# (c) FLRW with lapse and spatial curvature k
a = sp.Function("a")(t)
N = sp.Function("N")(t)
kk = sp.symbols("k", real=True)
gF = sp.diag(-N ** 2, a ** 2 / (1 - kk * r ** 2), a ** 2 * r ** 2, a ** 2 * r ** 2 * sp.sin(th) ** 2)
GB, K, R2, Rs = riemann_all(gF, [t, r, th, ph])
GBflat = sp.simplify(GB.subs(kk, 0).subs(N, 1).doit())
H = a.diff(t) / a
assert sp.simplify(GBflat - 24 * H ** 2 * (H.diff(t) + H ** 2)) == 0
res["GB_FLRW_flat"] = "24 H^2 (Hdot + H^2) = 24 H^2 addot/a   [checked]"
# sqrt(-g) GB as a total derivative with lapse and curvature: d/dt [ 8 adot (adot^2/N^2 + 3 k)/N ] (per unit comoving volume factor)
tot = sp.diff(8 * a.diff(t) * (a.diff(t) ** 2 / N ** 2 + 3 * kk) / N, t)
chk = sp.simplify(N * a ** 3 * GB - tot)
res["N a^3 GB == d/dt[8 adot (adot^2/N^2 + 3k)/N]"] = bool(chk == 0)

# (d) GB in a perfect fluid: algebraic identity from the Weyl decomposition (any metric)
rho, p, kap = sp.symbols("rho p kappa", positive=True)
Ric2_fluid = kap ** 2 * (rho ** 2 + 3 * p ** 2)        # R_mn R^mn for R_mn = kappa (T_mn - g T/2), T = -rho + 3p ... check below
Rsc = kap * (rho - 3 * p)
# explicit: R_mn = kappa[(rho+p) u u + (rho-p) g/2]
ric_tt = kap * ((rho + p) - (rho - p) / 2)   # orthonormal frame component R_00
ric_ii = kap * (rho - p) / 2
Ric2_explicit = sp.simplify(ric_tt ** 2 + 3 * ric_ii ** 2)
assert sp.simplify(Ric2_explicit - kap ** 2 * (rho ** 2 + 3 * p ** 2)) == 0
GB_minus_C2 = sp.simplify(-2 * Ric2_fluid + sp.Rational(2, 3) * Rsc ** 2)
res["GB - Weyl^2 in a perfect fluid"] = str(sp.factor(GB_minus_C2))
assert sp.simplify(GB_minus_C2 + sp.Rational(4, 3) * kap ** 2 * rho * (rho + 3 * p)) == 0
# cross-check on FLRW (Weyl = 0): 24 H^2 addot/a with H^2 = kappa rho/3, addot/a = -kappa (rho+3p)/6
assert sp.simplify(24 * (kap * rho / 3) * (-kap * (rho + 3 * p) / 6) + sp.Rational(4, 3) * kap ** 2 * rho * (rho + 3 * p)) == 0
res["GB_matter_centre"] = "-(4/3) kappa^2 rho (rho+3p)  [Weyl = 0 at an isotropic centre; equals FLRW value identically]"

# (e) Weyl^2 in a static sphere, direct numeric spot check of the full formula with TOV imposed
nu = sp.Function("nu")(r)
m = sp.Function("m")(r)
gS = sp.diag(-sp.exp(2 * nu), 1 / (1 - 2 * m / r), r ** 2, r ** 2 * sp.sin(th) ** 2)
GBs, Ks, R2s, Rss = riemann_all(gS, [t, r, th, ph])
# impose G = 1 units: kappa = 8 pi; arbitrary numbers
import random
random.seed(3)
ok = True
for _ in range(4):
    r0 = random.uniform(1.0, 3.0); m0 = random.uniform(0.05, 0.3); rho0 = random.uniform(0.001, 0.02); p0 = random.uniform(0.0005, 0.01)
    drho = random.uniform(-0.01, 0.0)
    dnu = (m0 + 4 * sp.pi * r0 ** 3 * p0) / (r0 * (r0 - 2 * m0))
    dm = 4 * sp.pi * r0 ** 2 * rho0
    dp = -(rho0 + p0) * dnu
    d2m = 8 * sp.pi * r0 * rho0 + 4 * sp.pi * r0 ** 2 * drho
    # d2nu from differentiating dnu
    rr = sp.symbols("rr")
    mf, pf = sp.Function("mf")(rr), sp.Function("pf")(rr)
    dnu_expr = (mf + 4 * sp.pi * rr ** 3 * pf) / (rr * (rr - 2 * mf))
    d2nu = dnu_expr.diff(rr).subs({mf.diff(rr): dm, pf.diff(rr): dp}).subs({mf: m0, pf: p0, rr: r0})
    val = GBs.subs({nu.diff(r, 2): d2nu, m.diff(r, 2): d2m}).subs({nu.diff(r): dnu, m.diff(r): dm}).subs({m: m0, r: r0})
    val = sp.N(val)
    pred = sp.N(48 * (m0 - sp.Rational(4, 3) * sp.pi * r0 ** 3 * rho0) ** 2 / r0 ** 6 - sp.Rational(4, 3) * (8 * sp.pi) ** 2 * rho0 * (rho0 + 3 * p0))
    ok = ok and abs(val - pred) < 1e-9 * (abs(pred) + 1)
res["GB static fluid sphere == 48 (m - 4 pi r^3 rho/3)^2/r^6 - (4/3) kappa^2 rho(rho+3p)  (numeric, TOV imposed)"] = bool(ok)

# (f) scalar equation sign from the FLRW minisuperspace (independent of any covariant formula)
W = sp.Function("W")(t)
xi, lam, W0 = sp.symbols("xi lambda W0", positive=True)
U = lam * (W ** 2 - W0 ** 2) ** 2 / 4
f = -xi * W ** 2 / 2
# L = N a^3 [ -(dW)^2/2 - U ] + f * (N a^3 GB), with N a^3 GB = d/dt[8 adot^3/N^3] (k = 0)
Lmini = a ** 3 * (W.diff(t) ** 2 / (2 * N) - N * U) + f * sp.diff(8 * a.diff(t) ** 3 / N ** 3, t)
EL_W = sp.simplify((sp.diff(Lmini, W) - sp.diff(sp.diff(Lmini, W.diff(t)), t)).subs(N, 1).doit() / a ** 3)
GBf = 24 * H ** 2 * (H.diff(t) + H ** 2)
target = -(W.diff(t, 2) + 3 * H * W.diff(t)) - U.diff(W) - xi * W * GBf   # box W = -(Wddot + 3H Wdot) = U' + xi W GB
res["scalar eq: box W = U'(W) + xi W GB"] = bool(sp.simplify(EL_W - target) == 0)
Wv, G = sp.symbols("Wv G", real=True)
Ueff = (lam * (Wv ** 2 - W0 ** 2) ** 2 / 4 + xi * Wv ** 2 * G / 2)
res["m_eff^2(W=0)"] = str(sp.simplify(Ueff.diff(Wv, 2).subs(Wv, 0)))
res["tracking W^2"] = str(sp.solve(sp.Eq(Ueff.diff(Wv) / Wv, 0), Wv ** 2))
# bootstrap
s = sp.symbols("s", positive=True)
xi_b = sp.solve(sp.Eq(-lam * W0 ** 2 + xi * 24 / ell ** 4, 0), xi)[0]
res["xi at marginal bootstrap"] = str(xi_b)
res["eta = 2 xi (|Phi|^2 = W^2/2)"] = str(2 * xi_b)
res["note"] = ("task text guessed eta = lambda W0^2 ell^4/24; with |Phi|^2 = W^2/2 and m_eff^2 = -lambda W0^2 + xi GB the marginal value is "
               "xi = lambda W0^2 ell^4/24, i.e. eta = lambda W0^2 ell^4/12 (factor 2 from the normalisation of Phi).")
# de Sitter self-consistency: W = 0 -> f = 0, f' = 0 -> exact GR + Lambda with rho_c: H^2 = kappa rho_c/3 = 1/ell^2 by definition of ell
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
