#!/usr/bin/env python3
"""G step 1: the tower and its spherical reduction (all symbolic, sympy).

A. engine check: sectional curvatures against a brute-force 6D Riemann tensor.
B. Lovelock in D = 4 + p with a round sphere: E_N = [(D-2)!/(D-2n-1)!] d/dr[r^(D-1) psi^n] (Wheeler polynomial),
   E_f = N' r^(D-2) * d(psi^n)/dpsi * const  -> single zero at D = 4 for every n >= 2, finite D -> 4 limit.
C. covariant 2D reduction (general 2D metric gamma_ab(v,r) and radius field R(v,r)): closed form of L_n and of the
   regularized, normalized 2D Lagrangian; Euler-Lagrange equations on the Vaidya-type ansatz
   ds^2 = -N^2 f dv^2 + 2 N dv dr + r^2 dOmega, f = 1 - r^2 psi(v,r), N = N(v,r): Birkhoff and generalized Vaidya.
D. h-class identities for the two declared towers (GH: Hayward, GC: Catalan/qOS) and the bridge variable u.
E. flat-internal Kaluza-Klein (shift-symmetric Horndeski) tower in static spherical symmetry: scalar current branches
   order by order (is there a common spherical branch?), planar case.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import sympy as sp

from g_engine import (euler_lagrange, flrw_curvatures, lovelock_general_p, lovelock_order_p, lovelock_terms,
                      static_curvatures)

OUT = Path(__file__).with_suffix(".json")
res = {}
T0 = time.time()
r, v, t = sp.symbols("r v t", positive=True)
p, lam, ell, M = sp.symbols("p lam ell M", positive=True)

# ------------------------------------------------------------------ A. engine check (6D brute force)
def brute_sectional(g, x):
    n = len(x)
    gi = g.inv()
    Gam = [[[sum(gi[a, d] * (sp.diff(g[d, b], x[c]) + sp.diff(g[d, c], x[b]) - sp.diff(g[b, c], x[d]))
                 for d in range(n)) / 2 for c in range(n)] for b in range(n)] for a in range(n)]

    def Riem(a, b, c, d):
        return (sp.diff(Gam[a][b][d], x[c]) - sp.diff(Gam[a][b][c], x[d])
                + sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(n)))
    K = {(a, b): sp.simplify(gi[b, b] * Riem(a, b, a, b)) for a in range(n) for b in range(a + 1, n)}
    off = sum(1 for a in range(n) for b in range(n) for c in range(n) for d in range(c + 1, n)
              if a != b and {a, b} != {c, d} and sp.simplify(Riem(a, b, c, d)) != 0)
    return K, off


Nf, ff_, ph_ = sp.Function("N")(r), sp.Function("f")(r), sp.Function("phi")(r)
th, chi, vph, xi = sp.symbols("theta chi varphi xi", positive=True)
g6 = sp.diag(-Nf ** 2 * ff_, 1 / ff_, r ** 2, r ** 2 * sp.sin(th) ** 2, sp.exp(2 * ph_) / lam,
             sp.exp(2 * ph_) / lam * sp.sin(chi) ** 2)
K6, off6 = brute_sectional(g6, [t, r, th, vph, chi, xi])
ext, Kee, Key, Kyy = static_curvatures(Nf, ff_, ph_, r, lam)
pairs = {(0, 1): Kee[frozenset(("t", "r"))], (0, 2): Kee[frozenset(("t", "th"))], (1, 2): Kee[frozenset(("r", "th"))],
         (2, 3): Kee[frozenset(("th", "ph"))], (0, 4): Key["t"], (1, 4): Key["r"], (2, 4): Key["th"], (4, 5): Kyy}
resA = {str(k): str(sp.simplify(K6[k] - val)) for k, val in pairs.items()}
aN, aphi = sp.Function("N")(t), sp.Function("phi")(t)
aa = sp.Function("a")(t)
x1, x2, x3 = sp.symbols("x1 x2 x3")
g6c = sp.diag(-aN ** 2, aa ** 2, aa ** 2, aa ** 2, sp.exp(2 * aphi) / lam, sp.exp(2 * aphi) / lam * sp.sin(chi) ** 2)
K6c, off6c = brute_sectional(g6c, [t, x1, x2, x3, chi, xi])
extc, Keec, Keyc, Kyyc = flrw_curvatures(aN, aa, aphi, t, lam)
pairsc = {(0, 1): Keec[frozenset(("t", "x1"))], (1, 2): Keec[frozenset(("x1", "x2"))], (0, 4): Keyc["t"],
          (1, 4): Keyc["x1"], (4, 5): Kyyc}
resAc = {str(k): str(sp.simplify(K6c[k] - val)) for k, val in pairsc.items()}
res["A_engine_check"] = {"static_residuals": resA, "static_offdiagonal_nonzero": off6,
                         "flrw_residuals": resAc, "flrw_offdiagonal_nonzero": off6c,
                         "pass": all(x == "0" for x in list(resA.values()) + list(resAc.values())) and off6 == 0 and off6c == 0}
print("A", res["A_engine_check"]["pass"], round(time.time() - T0, 1))

# ------------------------------------------------------------------ B. Wheeler polynomial, symbolic p
psi = sp.Function("psi")(r)
ext, Kee, Key, Kyy = static_curvatures(Nf, ff_, sp.log(r), r, 1)
Key["th"] = Key["ph"] = Kee[frozenset(("th", "ph"))]          # round S^(2+p): all angular sectional curvatures = psi
resB = {}
Dsym = sp.Symbol("D")
for n in (1, 2, 3, 4, 5):
    Ln = lovelock_general_p(n, ext, Kee, Key, Kyy, p)
    L = Nf * r ** (2 + p) * Ln
    EN = euler_lagrange(L, Nf, r)
    Ef = euler_lagrange(L, ff_, r)
    EN1 = EN.subs(Nf, 1).doit().subs(ff_, 1 - r ** 2 * psi).doit()
    ratioN = sp.factor(sp.simplify(EN1 / sp.diff(r ** (3 + p) * psi ** n, r)))
    Ef_g = Ef.subs(ff_, 1 - r ** 2 * psi).doit()
    ratiof = sp.factor(sp.simplify(Ef_g / (sp.diff(Nf, r) * r ** (1 + p) * n * psi ** (n - 1))))
    lim = sp.limit(ratioN / p, p, 0) if n >= 2 else ratioN.subs(p, 0)
    resB[n] = {"E_N/(r^(D-1) psi^n)'": str(sp.factor(ratioN.subs(p, Dsym - 4))),
               "E_f/(N' r^(D-3) n psi^(n-1))": str(sp.factor(ratiof.subs(p, Dsym - 4))),
               "D->4 coefficient of p (E_N)": str(lim),
               "expected 2 (2n-4)!": 2 * math.factorial(2 * n - 4) if n >= 2 else 2}
    print("B", n, resB[n], round(time.time() - T0, 1))
res["B_wheeler"] = resB

# ------------------------------------------------------------------ C. covariant 2D reduction
# closed form (derived by counting matchings on {a0, a1} + P = D-2 equivalent sphere directions):
# L_n = ff(P, 2n-2) [2n K2 psi^(n-1) + 4n(n-1) detS psi^(n-2) + 2n (P-2n+2) trS psi^(n-1) + (P-2n+2)(P-2n+1) psi^n]
K2, s1, s2, ps = sp.symbols("K2 s1 s2 psi_")
extd = ["t", "r"]


def lovelock_round(n, P):
    tot = 0
    Kee2 = {frozenset(("t", "r")): K2}
    Key2 = {"t": s1, "r": s2}
    for m, q, prod in lovelock_terms(n, extd, Kee2, Key2, ps):
        tot += sp.ff(P, m) / (2 ** q * sp.factorial(q)) * prod
    return sp.expand(2 ** n * sp.factorial(n) * tot)


Psym = sp.Symbol("P")
trS, detS = sp.symbols("trS detS")
closed_ok = {}
for n in (1, 2, 3, 4, 5):
    eng = lovelock_round(n, Psym)
    cl = sp.ff(Psym, 2 * n - 2) * (2 * n * K2 * ps ** (n - 1) + 4 * n * (n - 1) * s1 * s2 * ps ** (n - 2) * (1 if n >= 2 else 0)
                                   + 2 * n * (Psym - 2 * n + 2) * (s1 + s2) * ps ** (n - 1)
                                   + (Psym - 2 * n + 2) * (Psym - 2 * n + 1) * ps ** n)
    closed_ok[n] = sp.simplify(eng - sp.expand(cl)) == 0
res["C_closed_form_L_n_matches_engine"] = closed_ok
print("C closed", closed_ok)


def L2D_reg(n, Rf):
    """normalized regularized 2D Lagrangian density (without sqrt(-gamma)) as a function of K2, psi, trS, detS, R.
    Normalization: static E_N = 2 d/dr[r^3 psi^n] (GR: n = 1)."""
    P = 2 + p
    Ln = sp.ff(P, 2 * n - 2) * (2 * n * K2 * ps ** (n - 1) + (4 * n * (n - 1) * detS * ps ** (n - 2) if n >= 2 else 0)
                                + 2 * n * (P - 2 * n + 2) * trS * ps ** (n - 1)
                                + (P - 2 * n + 2) * (P - 2 * n + 1) * ps ** n)
    dens = Rf ** (2 + p) * Ln
    if n == 1:
        return sp.simplify(dens.subs(p, 0))
    return sp.simplify(sp.diff(dens, p).subs(p, 0) / math.factorial(2 * n - 4))


Rsym = sp.Symbol("R", positive=True)
res["C_2D_lagrangians"] = {n: str(sp.factor(L2D_reg(n, Rsym))) for n in (1, 2, 3, 4)}
print("C L2D", res["C_2D_lagrangians"])

# jets for fields A, B, C (gamma = [[-A, B],[B, C]] in coordinates (v, r)) and R
names = ["A", "B", "C", "R"]
jet = {}
for q in names:
    for suf in ["", "_v", "_r", "_vv", "_vr", "_rr"]:
        jet[q + suf] = sp.Symbol(q + suf)
Xc = [v, r]


def d(q, *idx):
    suf = "".join("vr"[i] for i in sorted(idx))
    return jet[q + ("_" + suf if suf else "")]


gam = sp.Matrix([[-jet["A"], jet["B"]], [jet["B"], jet["C"]]])
detg = gam.det()
gi = sp.simplify(gam.inv())
comp = {(0, 0): ("A", -1), (0, 1): ("B", 1), (1, 0): ("B", 1), (1, 1): ("C", 1)}


def dg(a, b, c):                       # d_c gamma_ab (jet)
    q, s = comp[(a, b)]
    return s * d(q, c)


def ddg(a, b, c, e):
    q, s = comp[(a, b)]
    return s * d(q, c, e)


Gam = [[[sum(gi[a, e] * (dg(e, b, c) + dg(e, c, b) - dg(b, c, e)) for e in range(2)) / 2 for c in range(2)]
        for b in range(2)] for a in range(2)]
# Gaussian curvature of a 2D metric from R_{0101}: R_{abcd} = (1/2)(g_ad,bc + g_bc,ad - g_ac,bd - g_bd,ac) + g_ef(G^e_bc G^f_ad - G^e_bd G^f_ac)
R0101 = (sp.Rational(1, 2) * (ddg(0, 1, 1, 0) + ddg(1, 0, 0, 1) - ddg(0, 0, 1, 1) - ddg(1, 1, 0, 0))
         + sum(gam[e, f_] * (Gam[e][1][0] * Gam[f_][0][1] - Gam[e][1][1] * Gam[f_][0][0]) for e in range(2) for f_ in range(2)))
K2_expr = sp.simplify(R0101 / detg)   # sectional curvature (positive for dS2 with our conventions; checked below)
dR = [d("R", 0), d("R", 1)]
ddR = [[d("R", a, b) - sum(Gam[e][a][b] * dR[e] for e in range(2)) for b in range(2)] for a in range(2)]
Smix = sp.Matrix(2, 2, lambda a, b: -sum(gi[a, c] * ddR[c][b] for c in range(2)) / jet["R"])
trS_expr = sp.simplify(Smix.trace())
detS_expr = sp.simplify(Smix.det())
psi_expr = sp.simplify((1 - sum(gi[a, b] * dR[a] * dR[b] for a in range(2) for b in range(2))) / jet["R"] ** 2)
sqrtg = sp.sqrt(-detg)

psiF = sp.Function("psi")(v, r)
NF = sp.Function("N")(v, r)
fF = 1 - r ** 2 * psiF
bg_funcs = {"A": NF ** 2 * fF, "B": NF, "C": sp.Integer(0), "R": r}


def bg_sub(expr):
    sub = {}
    for q in names:
        F = bg_funcs[q]
        sub[jet[q]] = F
        sub[jet[q + "_v"]] = sp.diff(F, v)
        sub[jet[q + "_r"]] = sp.diff(F, r)
        sub[jet[q + "_vv"]] = sp.diff(F, v, 2)
        sub[jet[q + "_vr"]] = sp.diff(F, v, r)
        sub[jet[q + "_rr"]] = sp.diff(F, r, 2)
    return expr.subs(sub, simultaneous=True)


# sanity: static Schwarzschild-dS in these coordinates gives K2 = -f''/2, psi = (1-f)/r^2
chk = bg_sub(K2_expr).subs(NF, 1).doit()
res["C_K2_check_(-f''/2)"] = str(sp.simplify(chk + sp.diff(fF, r, 2) / 2))
chk2 = sp.simplify(bg_sub(psi_expr).subs(NF, 1).doit() - psiF)
res["C_psi_check"] = str(chk2)


def EL_2D(n):
    Ldens = sqrtg * L2D_reg(n, jet["R"]).subs({K2: K2_expr, ps: psi_expr, trS: trS_expr, detS: detS_expr, Rsym: jet["R"]})
    out = {}
    for q in names:
        e = bg_sub(sp.diff(Ldens, jet[q]))
        for i, suf in enumerate(["_v", "_r"]):
            e -= sp.diff(bg_sub(sp.diff(Ldens, jet[q + suf])), Xc[i])
        e += sp.diff(bg_sub(sp.diff(Ldens, jet[q + "_vv"])), v, 2)
        e += sp.diff(bg_sub(sp.diff(Ldens, jet[q + "_vr"])), v, r)
        e += sp.diff(bg_sub(sp.diff(Ldens, jet[q + "_rr"])), r, 2)
        out[q] = sp.simplify(e)
    return out


resC = {}
for n in (1, 2, 3):
    E = EL_2D(n)
    W = r ** 3 * psiF ** n
    hp = n * psiF ** (n - 1)
    # expected structure (GR, n = 1, is the template): combinations proportional to d_r W, d_v W and N_r h'
    cand = {
        "E_A / (N_r r h'/N^2)": sp.simplify(E["A"] / (sp.diff(NF, r) * r * hp / NF ** 2)),
        "E_B / d_r W  at N=1": sp.simplify(E["B"].subs(NF, 1).doit() / sp.diff(W, r)),
        "E_C / d_v W  at N=1": sp.simplify(E["C"].subs(NF, 1).doit() / sp.diff(W, v)) if True else None,
        "E_C at N=1 minus [c1 d_v W + c2 f d_r W]": None,
        "E_R at N=1 on d_rW=0? (expressed)": None,
    }
    # E_C: fit c1, c2
    c1, c2 = sp.symbols("c1 c2")
    EC1 = sp.expand(E["C"].subs(NF, 1).doit())
    trial = sp.expand(EC1 - c1 * sp.diff(W, v) - c2 * fF * sp.diff(W, r))
    sol = sp.solve(sp.Poly(trial, sp.diff(psiF, v), sp.diff(psiF, r)).coeffs(), [c1, c2], dict=True)
    cand["E_C at N=1 minus [c1 d_v W + c2 f d_r W]"] = str(sol)
    # E_R (angular equation) at N = 1: should vanish when W = W0 = const (psi^n = W0/r^3), d_v psi = 0
    W0 = sp.Symbol("W0", positive=True)
    psol = (W0 / r ** 3) ** sp.Rational(1, n)
    ER1 = E["R"].subs(NF, 1).doit().subs(psiF, psol).doit()
    cand["E_R at N=1 on d_rW=0? (expressed)"] = str(sp.simplify(ER1))
    resC[n] = {k: str(val) for k, val in cand.items()}
    print("C EL n =", n, resC[n], round(time.time() - T0, 1))
res["C_2D_equations_on_Vaidya_ansatz"] = resC
res["C_statement"] = ("On ds^2 = -N^2 f dv^2 + 2N dv dr + r^2 dOmega the order-n equations are: E_A ~ N_r r h'(psi) (so N = N(v), "
                      "gauge), E_B ~ d_r[r^3 psi^n], E_C ~ d_v[r^3 psi^n] + f d_r[...]; summing the tower: r^3 h(psi) = 2 m(v) "
                      "with dm/dv fixed by T_vv (generalized Vaidya), and in vacuum m = const (Birkhoff). Checked for n = 1, 2, 3.")

# ------------------------------------------------------------------ D. h-class identities for the declared towers
u, x_, y = sp.symbols("u x y", positive=True)
k = sp.Symbol("k", integer=True, positive=True)
hGH = y / (1 - y)                      # ell^2 h as a function of y = ell^2 psi
hGC = (1 - sp.sqrt(1 - 4 * y)) / 2
serGH = sp.series(hGH, y, 0, 8).removeO()
serGC = sp.series(hGC, y, 0, 8).removeO()
cat = [sp.catalan(n - 1) for n in range(1, 8)]
resD = {
    "GH_series_coeffs": [str(serGH.coeff(y, n)) for n in range(1, 8)],
    "GC_series_coeffs": [str(serGC.coeff(y, n)) for n in range(1, 8)],
    "Catalan(n-1)": [str(c) for c in cat],
    "GH_inverse G(u)": str(sp.simplify(sp.solve(sp.Eq(hGH, u), y)[0])),
    "GC_inverse G(u) (check u(1-u))": str(sp.simplify(hGC.subs(y, u * (1 - u)).subs(u, sp.Rational(1, 3)) - sp.Rational(1, 3))),
}
# static metric functions
rr, MM, LL = sp.symbols("r M ell", positive=True)
uu = 2 * MM * LL ** 2 / rr ** 3
fGH = sp.simplify(1 - rr ** 2 / LL ** 2 * (uu / (1 + uu)))
fGC = sp.simplify(1 - rr ** 2 / LL ** 2 * (uu * (1 - uu)))
resD["f_GH"] = str(sp.factor(fGH)) + "   (Hayward: 1 - 2 M r^2/(r^3 + 2 M ell^2))"
resD["f_GH_minus_Hayward"] = str(sp.simplify(fGH - (1 - 2 * MM * rr ** 2 / (rr ** 3 + 2 * MM * LL ** 2))))
resD["f_GC_minus_qOS"] = str(sp.simplify(fGC - (1 - 2 * MM / rr + 4 * LL ** 2 * MM ** 2 / rr ** 4)))
# effective stress of f = 1 - 2 m_eff(r)/r in GR language: 8 pi rho = 2 m_eff'/r^2, p_r = -rho, p_t = -rho - r rho'/2
for nm, Fu in (("GH", 1 / (1 + u)), ("GC", 1 - u)):
    meff = MM * Fu.subs(u, uu)
    rho = sp.diff(meff, rr) / (4 * sp.pi * rr ** 2)
    pt = -rho - rr * sp.diff(rho, rr) / 2
    rho_c = 3 / (8 * sp.pi * LL ** 2)
    resD[f"{nm}_rho/rho_c"] = str(sp.factor(sp.simplify((rho / rho_c).subs(MM, u * rr ** 3 / (2 * LL ** 2)))))
    resD[f"{nm}_(rho+p_t)/rho_c"] = str(sp.factor(sp.simplify(((rho + pt) / rho_c).subs(MM, u * rr ** 3 / (2 * LL ** 2)))))
res["D_h_class"] = resD
print("D", resD)

# ------------------------------------------------------------------ E. flat-internal KK tower, static spherical: scalar branches
phiF = sp.Function("phi")(r)
kk = sp.Symbol("kappa")               # horizon curvature: 1 sphere, 0 plane
resE = {}
w = sp.Symbol("w")
fS, fpS = sp.symbols("f fp")
for n in (2, 3, 4):
    ext, Kee, Key, Kyy = static_curvatures(Nf, ff_, phiF, r, 0)
    Kee[frozenset(("th", "ph"))] = (kk - ff_) / r ** 2
    L0, L1 = lovelock_order_p(n, ext, Kee, Key, Kyy)
    L = Nf * r ** 2 * (phiF * L0 + L1)
    Ephi = euler_lagrange(L, phiF, r)
    # total current: E_phi = -dJ/dr.  Evaluate at N = 1, then integrate E_phi symbolically by ansatz:
    J = sp.diff(L, sp.diff(phiF, r)) - sp.diff(sp.diff(L, sp.diff(phiF, r, 2)), r)
    # n = 2: phi * (r^2 GB) with r^2 GB = -4 d/dr[(kappa - f) f'] at N = 1  ->  Q = -4 (kappa - f) f'
    Q = -4 * (kk - ff_) * sp.diff(ff_, r) if n == 2 else 0
    assert n != 2 or sp.simplify((Nf * r ** 2 * L0).subs(Nf, 1).doit() - sp.diff(Q, r)) == 0
    J1 = sp.simplify(J.subs(Nf, 1).doit() - Q)
    chk = sp.simplify(Ephi.subs(Nf, 1).doit() + sp.diff(J1, r))
    Jw = sp.factor(sp.simplify(J1.subs(sp.diff(phiF, r), w / r).subs({sp.diff(ff_, r): fpS}).subs(ff_, fS)))
    resE[n] = {"E_phi + dJ/dr": str(chk), "J_total(N=1), w = r phi'": str(Jw)}
    print("E", n, resE[n], round(time.time() - T0, 1))
res["E_flat_KK_static_scalar_current"] = resE
res["E_statement"] = ("Shift-symmetric (flat internal space) tower: the scalar current at order n factorizes as "
                      "(f' - 2 f phi')(...)(c_n f (w-1)^2 - kappa) with an order-dependent c_n for the sphere (kappa = 1): no "
                      "common spherical branch for the whole tower; for kappa = 0 (plane) w = 1 solves every order.")

res["runtime_s"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1, default=str))
print("written", OUT)
