#!/usr/bin/env python3
"""H step 1: re-derivation of the k != 0 FLRW equations of the curvature tower from the 2D (spherical) action.

Own engine, nothing imported from G_nonpolynomial_gravity/.  Differences from the builder (metric components A, B, C,
Eddington-Finkelstein / PG backgrounds, d/dp generating formula) and from the verifier (numerical off-shell jets):
  * ADM variables: gamma = -N^2 dt^2 + Lam^2 (dx + b dt)^2, fields (N, b, Lam, R)(t, x);
  * closed-form Lagrangians exactly as printed in the G report (L_1, L_2 with ln R, L_n for n >= 3);
  * fully symbolic Euler-Lagrange expressions on FLRW with spatial curvature, a(t) an arbitrary function (off shell).

Action: S = (1/16 pi G) 4 pi Int d^2x sqrt(-gamma) [L_1 + sum_n c_n ell^(2(n-1)) L_n] + S_m,
        delta S_m = (1/2) Int d^4x sqrt(-g) T^{mu nu} delta g_{mu nu}  (perfect fluid at rest in the FLRW frame).
With E_q := delta(sqrt(-gamma) L)/delta q the field equations are
        E_N = 16 pi G Lam R^2 rho,   E_b = 0,   E_Lam = -16 pi G N R^2 p,   E_R = -32 pi G N Lam R p.
Claims tested for n = 1..5 and k > 0, k = 0, k < 0 (psi = H^2 + k/a^2):
        E_N^(n) = 6 Lam R^2 psi^n,  E_b^(n) = 0,  E_Lam^(n) = 2 R^2 P_n,  E_R^(n) = 4 Lam R P_n,
        P_n = 3 psi^n + 2 n psi^(n-1) (Hdot - k/a^2).
Then: h(psi) = 8 pi G rho/3  and  h'(psi)(Hdot - k/a^2) = -4 pi G (rho + p).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import sympy as sp

T0 = time.time()
OUT = Path(__file__).with_suffix(".json")
res: dict = {}

FIELDS = ["N", "b", "Lam", "R"]
SUF = ["", "t", "x", "tt", "tx", "xx"]
J = {q: {s: sp.Symbol(f"{q}_{s}" if s else q) for s in SUF} for q in FIELDS}


def D(expr, v):
    """total derivative of an expression with jets of order <= 1"""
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
Gam = [[[sp.simplify(sum(gi[a, d] * (D(g[d, c1], X[c2]) + D(g[d, c2], X[c1]) - D(g[c1, c2], X[d])) for d in range(2)) / 2)
         for c2 in range(2)] for c1 in range(2)] for a in range(2)]


def riem_up(a, c1, c2, d):  # R^a_{c1 c2 d}
    return (D(Gam[a][c1][d], X[c2]) - D(Gam[a][c1][c2], X[d])
            + sum(Gam[a][c2][e] * Gam[e][c1][d] - Gam[a][d][e] * Gam[e][c1][c2] for e in range(2)))


R0101 = sum(g[0, a] * riem_up(a, 1, 0, 1) for a in range(2))
K2 = sp.simplify(R0101 / g.det())          # Gaussian curvature: R_abcd = K (g_ac g_bd - g_ad g_bc)
dR = [J["R"]["t"], J["R"]["x"]]
ddR = [[J["R"]["tt"], J["R"]["tx"]], [J["R"]["tx"], J["R"]["xx"]]]
hess = sp.Matrix(2, 2, lambda a, c: ddR[a][c] - sum(Gam[e][a][c] * dR[e] for e in range(2)))
Smat = -(gi * hess) / Rr
trS, detS = sp.simplify(Smat.trace()), sp.simplify(Smat.det())
psi_j = sp.simplify((1 - sum(gi[a, c] * dR[a] * dR[c] for a in range(2) for c in range(2))) / Rr ** 2)
sq = Nn * Lm                                # sqrt(-gamma) for N, Lam > 0

# sign self-test of K2: dS_2  -dt^2 + cosh(t)^2 dx^2  has K = +1
t, x = sp.symbols("t x", real=True)
subs_dS = {}
for q, e in (("N", sp.Integer(1)), ("b", sp.Integer(0)), ("Lam", sp.cosh(t)), ("R", sp.Integer(1))):
    for s in SUF:
        subs_dS[J[q][s]] = sp.diff(e, *[{"t": t, "x": x}[c] for c in s]) if s else e
res["selftest_K2_dS2 (must be 1)"] = str(sp.simplify(K2.subs(subs_dS)))
assert sp.simplify(K2.subs(subs_dS) - 1) == 0


def Lscal(n):
    if n == 1:
        return 2 * Rr ** 2 * (K2 + psi_j + 2 * trS)
    if n == 2:
        return 2 * Rr ** 2 * ((4 * K2 * psi_j + 8 * detS) * sp.log(Rr) + 6 * K2 * psi_j + 12 * detS + 4 * psi_j * trS - psi_j ** 2)
    return -Rr ** 2 * psi_j ** (n - 2) * (sp.Rational(2 * n, n - 2) * K2 * psi_j + sp.Rational(4 * n * (n - 1), n - 2) * detS
                                           - 4 * n * psi_j * trS + 2 * (2 * n - 3) * psi_j ** 2)


def EL_on(n, bg):
    """bg: dict field -> explicit expression in (t, x).  Returns dict field -> Euler-Lagrange expression."""
    Ld = sq * Lscal(n)
    sub = {}
    for q in FIELDS:
        for s in SUF:
            sub[J[q][s]] = sp.diff(bg[q], *[{"t": t, "x": x}[c] for c in s]) if s else bg[q]
    out = {}
    for q in FIELDS:
        mom = {s: sp.diff(Ld, J[q][s]).subs(sub, simultaneous=True) for s in SUF}
        e = (mom[""] - sp.diff(mom["t"], t) - sp.diff(mom["x"], x)
             + sp.diff(mom["tt"], t, 2) + sp.diff(mom["tx"], t, x) + sp.diff(mom["xx"], x, 2))
        out[q] = e
    return out


a = sp.Function("a", positive=True)(t)
qk = sp.Symbol("q", positive=True)          # sqrt(|k|)
H = sp.diff(a, t) / a
Hd = sp.diff(H, t)
cases = {"k>0": (sp.sin(qk * x) / qk, qk ** 2), "k=0": (x, sp.Integer(0)), "k<0": (sp.sinh(qk * x) / qk, -qk ** 2)}
tab = {}
all_zero = True
for lab, (Sk, kk) in cases.items():
    bg = {"N": sp.Integer(1), "b": sp.Integer(0), "Lam": a, "R": a * Sk}
    psi = H ** 2 + kk / a ** 2
    tab[lab] = {}
    for n in (1, 2, 3, 4, 5):
        E = EL_on(n, bg)
        Pn = 3 * psi ** n + 2 * n * psi ** (n - 1) * (Hd - kk / a ** 2)
        r = {
            "E_N - 6 Lam R^2 psi^n": sp.simplify(sp.expand(sp.simplify(E["N"] - 6 * a * (a * Sk) ** 2 * psi ** n))),
            "E_b": sp.simplify(E["b"]),
            "E_Lam - 2 R^2 P_n": sp.simplify(sp.expand(sp.simplify(E["Lam"] - 2 * (a * Sk) ** 2 * Pn))),
            "E_R - 4 Lam R P_n": sp.simplify(sp.expand(sp.simplify(E["R"] - 4 * a * (a * Sk) * Pn))),
        }
        tab[lab][n] = {k_: str(v) for k_, v in r.items()}
        all_zero &= all(v == 0 for v in r.values())
        print(lab, n, tab[lab][n], round(time.time() - T0, 1), flush=True)
res["FLRW_residuals (all must be 0)"] = tab
res["FLRW_all_residuals_zero"] = bool(all_zero)
res["field_equations"] = {
    "matter_coupling": "E_N = 16 pi G Lam R^2 rho, E_b = 0, E_Lam = -16 pi G N R^2 p, E_R = -32 pi G N Lam R p (from delta S_m = 1/2 Int sqrt(-g) T^{mu nu} delta g_{mu nu})",
    "order_n": "psi^n = 8 pi G rho_n/3 ;  3 psi^n + 2 n psi^(n-1)(Hdot - k/a^2) = -8 pi G p_n",
    "tower": "h(psi) = 8 pi G rho/3,  h'(psi)(Hdot - k/a^2) = -4 pi G (rho + p),  psi = H^2 + k/a^2,  h = psi + sum_n c_n ell^(2(n-1)) psi^n",
    "n=1 check": "3(H^2 + k/a^2) = 8 pi G rho and 2 addot/a + H^2 + k/a^2 = -8 pi G p: the GR Friedmann equations with curvature (fixes the overall normalisation and sign)",
}

# ---------------------------------------------------------------- GH tower in the variable x = rho/rho_c (ell = 1)
xx, w, kk, aa, ps = sp.symbols("x w k a psi", positive=True)
hGH = ps / (1 - ps)
psi_sol = sp.solve(sp.Eq(hGH, xx), ps)[0]                       # 8 pi G rho/3 = x/ell^2
H2 = sp.simplify(psi_sol - kk / aa ** 2)
hp = sp.diff(hGH, ps).subs(ps, psi_sol)
Hdot = sp.simplify(kk / aa ** 2 - sp.Rational(3, 2) * (1 + w) * xx / hp)       # 4 pi G (rho+p) = (3/2)(1+w) x
Hdot_at_H0 = sp.simplify(Hdot.subs(kk, psi_sol * aa ** 2))
addot_over_a = sp.simplify(Hdot + H2)
res["GH_equations (ell = 1)"] = {
    "ell^2 psi": str(sp.simplify(psi_sol)),
    "ell^2 H^2": str(H2),
    "ell^2 Hdot": str(Hdot),
    "ell^2 Hdot at H = 0": str(sp.factor(Hdot_at_H0)),
    "ell^2 addot/a (k-independent)": str(sp.factor(addot_over_a)),
    "bounce condition": "H = 0 with Hdot > 0  <=>  k ell^2/a^2 = x/(1+x) and x > (1+3w)/2  [radiation: x > 1, dust: x > 1/2]",
    "series convergence": "ell^2 psi = x/(1+x) < 1 for every finite density: the power series of the tower converges on the whole solution, bounce included; h' = (1+x)^2 is finite at the bounce",
}
assert sp.simplify(Hdot_at_H0 - xx * (xx - (1 + 3 * w) / 2) / (1 + xx) ** 2) == 0
assert sp.simplify(addot_over_a - xx * (xx - (1 + 3 * w) / 2) / (1 + xx) ** 2) == 0

# ---------------------------------------------------------------- Kretschmann of closed FLRW (4D, own Riemann)
th, ph, ch = sp.symbols("theta phi chi", positive=True)
af = sp.Function("a", positive=True)(t)
crd = [t, ch, th, ph]
Kres = {}
for lab, Sk in (("k=+1", sp.sin(ch)), ("k=-1", sp.sinh(ch)), ("k=0", ch)):
    g4 = sp.diag(-1, af ** 2, af ** 2 * Sk ** 2, af ** 2 * Sk ** 2 * sp.sin(th) ** 2)
    g4i = g4.inv()
    G4 = [[[sum(g4i[i, l] * (sp.diff(g4[l, j], crd[m]) + sp.diff(g4[l, m], crd[j]) - sp.diff(g4[j, m], crd[l])) for l in range(4)) / 2
            for m in range(4)] for j in range(4)] for i in range(4)]

    def Rm(i, j, m, n_):
        return (sp.diff(G4[i][j][n_], crd[m]) - sp.diff(G4[i][j][m], crd[n_])
                + sum(G4[i][m][e] * G4[e][j][n_] - G4[i][n_][e] * G4[e][j][m] for e in range(4)))

    Rdn = {}
    for i in range(4):
        for j in range(4):
            for m in range(4):
                for n_ in range(4):
                    Rdn[(i, j, m, n_)] = sp.simplify(g4[i, i] * Rm(i, j, m, n_))
    Kr = sp.simplify(sum(Rdn[key] ** 2 * g4i[key[0], key[0]] * g4i[key[1], key[1]] * g4i[key[2], key[2]] * g4i[key[3], key[3]]
                         for key in Rdn))
    kval = {"k=+1": 1, "k=-1": -1, "k=0": 0}[lab]
    target = 12 * ((sp.diff(af, t, 2) / af) ** 2 + ((sp.diff(af, t) ** 2 + kval) / af ** 2) ** 2)
    Kres[lab] = {"K - 12[(addot/a)^2 + psi^2]": str(sp.simplify(Kr - target))}
    assert sp.simplify(Kr - target) == 0
    print("Kretschmann", lab, Kres[lab], round(time.time() - T0, 1), flush=True)
res["Kretschmann_closed_FLRW"] = Kres
A_ = xx * (xx - (1 + 3 * w) / 2) / (1 + xx) ** 2
B_ = xx / (1 + xx)
K_l4 = 12 * (A_ ** 2 + B_ ** 2)
res["GH_ell4_K(x, w)"] = {
    "formula": "ell^4 K = 12 [ (x (x - (1+3w)/2)/(1+x)^2)^2 + (x/(1+x))^2 ]  (k-independent as a function of x)",
    "limit x->inf": str(sp.limit(K_l4, xx, sp.oo)),
    "24 - ell^4 K, radiation (numerator over (1+x)^4)": str(sp.factor(sp.simplify((24 - K_l4.subs(w, sp.Rational(1, 3))) * (1 + xx) ** 4))),
    "24 - ell^4 K, dust (numerator over (1+x)^4)": str(sp.factor(sp.simplify((24 - K_l4.subs(w, 0)) * (1 + xx) ** 4))),
    "Ricci scalar": "ell^2 R_4 = 6 (addot/a + psi) ell^2 = 6 x (2x + 1 - 3w)/(2 (1+x)^2) -> 12; Weyl = 0",
}
# positivity of 24 - ell^4 K for all x > 0 and 0 <= w <= 1/3: all coefficients of the numerator polynomial positive?
num = sp.expand(sp.simplify((24 - K_l4) * (1 + xx) ** 4))
poly = sp.Poly(num, xx)
res["GH_ell4_K(x, w)"]["numerator coefficients in x (highest first)"] = [str(sp.factor(c)) for c in poly.all_coeffs()]

# ---------------------------------------------------------------- uniqueness lemma for a radiation + dust mixture
f_r = sp.Symbol("f_r", positive=True)       # radiation fraction of the density, 0 <= f_r <= 1
# g(a) = a^2 x/(1+x);  d ln g/d ln a = 2 - n_eff/(1+x),  n_eff = 3 + f_r;  s := 2(1+x) - n_eff
# d x/d ln a = -n_eff x,  d f_r/d ln a = -f_r (1 - f_r)
s_prime = 2 * (-(3 + f_r) * xx) + f_r * (1 - f_r)            # d s/d ln a
s_prime_root = sp.expand(s_prime.subs(xx, (1 + f_r) / 2))
res["uniqueness_lemma"] = {
    "statement": "g(a) = a^2 x/(1+x) (so that ell^2 H^2 = (g - k ell^2)/a^2).  g -> 0 for a -> 0 (g ~ a^2) and for a -> inf "
                 "(g ~ a^2 x).  d ln g/d ln a = s/(1+x), s = 2(1+x) - (3 + f_r).  At any zero of s: ds/dlna = "
                 + str(s_prime_root) + " < 0, so s has exactly one zero and g exactly one maximum g_max at x = (1 + f_r)/2.",
    "ds/dlna at a root": str(s_prime_root),
    "consequences": [
        "k ell^2 > g_max: no real solution (such a closed universe does not exist in GH)",
        "k ell^2 = g_max: static universe at x = (1+f_r)/2 (double root)",
        "k ell^2 < g_max: exactly two roots a_min < a_max; a_min is on the rising side of g, where x > (1+f_r)/2 = (1+3w_eff)/2, "
        "so Hdot > 0 there: a bounce; a_max is a turnaround. The solution oscillates between them: a unique bounce per cycle.",
    ],
    "g_max radiation (ell = 1, x = x_r/a^4)": "sqrt(x_r)/2 at x = 1",
    "g_max dust (ell = 1, x = x_m/a^3)": "(2 x_m)^(2/3)/3 at x = 1/2",
}
res["runtime_s"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k_: v for k_, v in res.items() if k_ != "FLRW_residuals (all must be 0)"}, indent=1))
