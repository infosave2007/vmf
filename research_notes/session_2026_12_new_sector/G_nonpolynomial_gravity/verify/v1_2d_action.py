#!/usr/bin/env python3
"""Verifier, step 1: independent check of the 2D (spherical) action written in the builder's report.

Own engine (nothing imported from the builder).  Fields gamma_ab = [[-A, C],[C, B]](t, r) and R(t, r).
Geometry is built on jet symbols (own Ricci-scalar route, K2 = R_2D/2), the momenta dL/dq_J are lambdified with mpmath
(50 digits) and the Euler-Lagrange expressions
    E_q = L_q - d_t L_{q_t} - d_r L_{q_r} + d_tt L_{q_tt} + d_tr L_{q_tr} + d_rr L_{q_rr}
are evaluated on explicit OFF-SHELL test backgrounds by high-precision numerical differentiation.
Coordinates differ from the builder's (Eddington-Finkelstein there): Schwarzschild-type gauge and comoving LTB gauge here.

Claims tested for n = 1..5 with the Lagrangians exactly as printed in the report:
 S  static gauge, arbitrary N(r), psi(r):  E_N / (r^3 psi^n)' and E_f / (N' r n psi^(n-1)) do not depend on n;
 T  time-dependent Schwarzschild gauge:    E_C / d_t(r^3 psi^n) does not depend on n (Birkhoff after summing the tower);
 L  comoving LTB gauge, arbitrary R(t,r), E(r):  E_C = 0, E_A / d_r(R^3 psi^n) and E_B / d_t(R^3 psi^n) do not depend on n;
 GB sqrt(-gamma) R^2 (4 K2 psi + 8 detS) (the coefficient of ln R in L2) has vanishing Euler-Lagrange expressions,
    so ln(R/R0) hides no scale R0."""
import itertools
import json
import time
from pathlib import Path

import mpmath as mp
import sympy as sp

mp.mp.dps = 50
T0 = time.time()
FIELDS = ["A", "B", "C", "R"]
SUF = ["", "t", "r", "tt", "tr", "rr"]
J = {q: {s: sp.Symbol(f"{q}_{s}" if s else q) for s in SUF} for q in FIELDS}
ALL = [J[q][s] for q in FIELDS for s in SUF]


def D(expr, x):
    """total derivative of an expression that contains jets of order <= 1"""
    tot = 0
    for q in FIELDS:
        tot += sp.diff(expr, J[q][""]) * J[q][x]
        tot += sp.diff(expr, J[q]["t"]) * J[q]["".join(sorted("t" + x, reverse=True))]
        tot += sp.diff(expr, J[q]["r"]) * J[q]["".join(sorted(x + "r", reverse=True))]
    return tot


X = ["t", "r"]
g = sp.Matrix([[-J["A"][""], J["C"][""]], [J["C"][""], J["B"][""]]])
det = g.det()
gi = g.inv()
Gam = [[[sum(gi[a, d] * (D(g[d, b], X[c]) + D(g[d, c], X[b]) - D(g[b, c], X[d])) for d in range(2)) / 2
         for c in range(2)] for b in range(2)] for a in range(2)]


def riem(a, b, c, d):
    return (D(Gam[a][b][d], X[c]) - D(Gam[a][b][c], X[d])
            + sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(2)))


ric = sp.Matrix(2, 2, lambda b, d: sum(riem(a, b, a, d) for a in range(2)))
K2 = sum(gi[a, b] * ric[a, b] for a in range(2) for b in range(2)) / 2
Rj = J["R"]
dR = [Rj["t"], Rj["r"]]
ddR = [[Rj["tt"], Rj["tr"]], [Rj["tr"], Rj["rr"]]]
hess = sp.Matrix(2, 2, lambda a, b: ddR[a][b] - sum(Gam[e][a][b] * dR[e] for e in range(2)))
S = -(gi * hess) / Rj[""]
trS, detS = S.trace(), S.det()
psi = (1 - sum(gi[a, b] * dR[a] * dR[b] for a in range(2) for b in range(2))) / Rj[""] ** 2
sq = sp.sqrt(-det)
K2s, pss, trs, dets = sp.symbols("K2 psi trS detS")
GEO = sp.lambdify(ALL, [K2, psi, trS, detS, sq], "mpmath")
dGEO = {}
for v in ALL:
    dGEO[v] = sp.lambdify(ALL, [sp.diff(e, v) for e in (K2, psi, trS, detS, sq)], "mpmath")


def Lscalar(n):
    R = sp.Symbol("Rr")
    if n == "GB":
        return R ** 2 * (4 * K2s * pss + 8 * dets), R
    if n == 1:
        return 2 * R ** 2 * (K2s + pss + 2 * trs), R
    if n == 2:
        return 2 * R ** 2 * ((4 * K2s * pss + 8 * dets) * sp.log(R) + 6 * K2s * pss + 12 * dets + 4 * pss * trs - pss ** 2), R
    return (-R ** 2 * pss ** (n - 2) * (sp.Rational(2 * n, n - 2) * K2s * pss + sp.Rational(4 * n * (n - 1), n - 2) * dets
                                        - 4 * n * pss * trs + 2 * (2 * n - 3) * pss ** 2)), R


class Theory:
    def __init__(self, n):
        Ls, R = Lscalar(n)
        self.f = sp.lambdify([K2s, pss, trs, dets, R], Ls, "mpmath")
        self.df = sp.lambdify([K2s, pss, trs, dets, R], [sp.diff(Ls, v) for v in (K2s, pss, trs, dets, R)], "mpmath")

    def momentum(self, jets, v):
        """d(sqrt(-gamma) L)/d v at the jet point (chain rule through K2, psi, trS, detS, sqrt, and explicit R)."""
        k2, ps, tr, de, s = GEO(*jets)
        dk2, dps, dtr, dde, ds = dGEO[v](*jets)
        Rv = jets[ALL.index(J["R"][""])]
        Lv = self.f(k2, ps, tr, de, Rv)
        dL = self.df(k2, ps, tr, de, Rv)
        tot = ds * Lv + s * (dL[0] * dk2 + dL[1] * dps + dL[2] * dtr + dL[3] * dde)
        if v == J["R"][""]:
            tot += s * dL[4]
        return tot


class Background:
    def __init__(self, exprs):
        t, r = sp.symbols("t r")
        self.t, self.r = t, r
        fs = []
        for q in FIELDS:
            e = exprs[q]
            fs += [e, sp.diff(e, t), sp.diff(e, r), sp.diff(e, t, 2), sp.diff(e, t, r), sp.diff(e, r, 2)]
        self.jets = sp.lambdify([t, r], fs, "mpmath")
        self.extra = {}

    def fun(self, name, expr):
        self.extra[name] = sp.lambdify([self.t, self.r], expr, "mpmath")


def EL(th, bgd, q, pt):
    t0, r0 = pt
    p = lambda s: (lambda tt, rr: th.momentum(bgd.jets(tt, rr), J[q][s]))
    return (p("")(t0, r0) - mp.diff(p("t"), (t0, r0), (1, 0)) - mp.diff(p("r"), (t0, r0), (0, 1))
            + mp.diff(p("tt"), (t0, r0), (2, 0)) + mp.diff(p("tr"), (t0, r0), (1, 1)) + mp.diff(p("rr"), (t0, r0), (0, 2)))


PTS = [(mp.mpf("0.31"), mp.mpf("1.37")), (mp.mpf("-0.23"), mp.mpf("1.19"))]
NS = [1, 2, 3, 4, 5]
TH = {n: Theory(n) for n in NS + ["GB"]}
t, r = sp.symbols("t r")
res = {}
fmt = lambda x: mp.nstr(x, 20)

# ---------------------------------------------------------------- S: static, off-shell
Nf = 1 + r ** 2 / 7 + r ** 3 / 31
psf = sp.Rational(1, 9) / (1 + r ** 3 / 5) + r / 50
ff = 1 - r ** 2 * psf
bgS = Background({"A": Nf ** 2 * ff, "B": 1 / ff, "C": sp.Integer(0), "R": r})
out, ok = {}, True
ref = None
for n in NS:
    rows = []
    for pt in PTS:
        EA, EB = EL(TH[n], bgS, "A", pt), EL(TH[n], bgS, "B", pt)
        sub = {t: pt[0], r: pt[1]}
        Nv, fv = mp.mpf(sp.N(Nf.subs(sub), 50)), mp.mpf(sp.N(ff.subs(sub), 50))
        EN = 2 * Nv * fv * EA
        Ef = Nv ** 2 * EA - EB / fv ** 2
        dW = mp.mpf(sp.N(sp.diff(r ** 3 * psf ** n, r).subs(sub), 50))
        den = mp.mpf(sp.N((sp.diff(Nf, r) * r * n * psf ** (n - 1)).subs(sub), 50))
        rows.append([EN / dW, Ef / den])
    out[n] = [[fmt(v) for v in row] for row in rows]
    if ref is None:
        ref = rows
    ok &= all(abs(rows[i][j] - ref[i][j]) < mp.mpf(10) ** -25 * max(1, abs(ref[i][j])) for i in range(2) for j in range(2))
    print("S", n, out[n], round(time.time() - T0, 1), flush=True)
res["S_static [E_N/(r^3 psi^n)', E_f/(N' r n psi^(n-1))] at two points"] = out
res["S_pass (n-independent to 1e-25)"] = bool(ok)
res["GB_static_EL (must be 0)"] = [fmt(EL(TH["GB"], bgS, q, PTS[0])) for q in FIELDS]

# ---------------------------------------------------------------- T: time-dependent Schwarzschild gauge
Nt = 1 + r ** 2 / 7 + t * r / 5 + t ** 2 / 3
pst = sp.Rational(1, 9) / (1 + r ** 3 / 5) + r / 50 + t / 40 + t * r / 60
ft = 1 - r ** 2 * pst
bgT = Background({"A": Nt ** 2 * ft, "B": 1 / ft, "C": sp.Integer(0), "R": r})
out, ok, ref = {}, True, None
for n in NS:
    rows = []
    for pt in PTS:
        sub = {t: pt[0], r: pt[1]}
        EC = EL(TH[n], bgT, "C", pt)
        rows.append(EC / mp.mpf(sp.N(sp.diff(r ** 3 * pst ** n, t).subs(sub), 50)))
    out[n] = [fmt(v) for v in rows]
    if ref is None:
        ref = rows
    ok &= all(abs(rows[i] - ref[i]) < mp.mpf(10) ** -25 * max(1, abs(ref[i])) for i in range(2))
    print("T", n, out[n], round(time.time() - T0, 1), flush=True)
res["T_birkhoff E_C/d_t(r^3 psi^n) at two points"] = out
res["T_pass (n-independent to 1e-25)"] = bool(ok)

# ---------------------------------------------------------------- L: LTB comoving gauge
Rf = r * (1 + t ** 2 / 5 + r * t / 7 + r ** 2 / 11) + t / 3 + 1
Ee = -r ** 2 / 10 + r ** 3 / 40
bgL = Background({"A": sp.Integer(1), "B": sp.diff(Rf, r) ** 2 / (1 + Ee), "C": sp.Integer(0), "R": Rf})
psl = (sp.diff(Rf, t) ** 2 - Ee) / Rf ** 2
out, ok, ref = {}, True, None
for n in NS:
    W = Rf ** 3 * psl ** n
    rows = []
    for pt in PTS:
        sub = {t: pt[0], r: pt[1]}
        EA, EB, EC = (EL(TH[n], bgL, q, pt) for q in ("A", "B", "C"))
        rows.append([EA / mp.mpf(sp.N(sp.diff(W, r).subs(sub), 50)), EB / mp.mpf(sp.N(sp.diff(W, t).subs(sub), 50)), EC])
    out[n] = [[fmt(v) for v in row] for row in rows]
    if ref is None:
        ref = rows
    ok &= all(abs(rows[i][j] - ref[i][j]) < mp.mpf(10) ** -25 * max(1, abs(ref[i][j])) for i in range(2) for j in range(2))
    ok &= all(abs(rows[i][2]) < mp.mpf(10) ** -25 for i in range(2))
    print("L", n, out[n], round(time.time() - T0, 1), flush=True)
res["L_LTB [E_A/d_r W, E_B/d_t W, E_C] at two points"] = out
res["L_pass (n-independent to 1e-25, E_C = 0)"] = bool(ok)
res["GB_LTB_EL (must be 0)"] = [fmt(EL(TH["GB"], bgL, q, PTS[1])) for q in FIELDS]
res["runtime_s"] = round(time.time() - T0, 1)
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if "pass" in k or "GB" in k}, indent=1))
