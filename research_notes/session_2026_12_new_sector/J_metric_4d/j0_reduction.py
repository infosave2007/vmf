#!/usr/bin/env python3
"""Task J, step 0: the spherical reduction of the two 4D actions reproduces the verified 2D tower equations.

(i)  exact rational arithmetic on random generic spherically symmetric 2-jets (time dependent, off-diagonal 2D metric):
     lifted blocks of action B equal the 2D quantities (P = psi, Hc = eta, T = tau, K = R2d); Z_(n) of action A
     equals the paper's 2D formula (znhorn) for n = 1..5 and, via the recursion, n = 6..8.
(ii) symbolic, 4D metric -N^2 f dt^2 + dr^2/f + r^2 dOmega: the 4D blocks equal the paper's (BuildingBlocksnf).
(iii) symbolic Euler-Lagrange equations of the reduced Lagrangian
        L_red = sqrt(-q) phi^2 [H2(psi) - H3(psi) eta + H4(psi) R2d + 2 H4'(psi)(eta^2 - tau)]
      for H = 6 psi^n (n = 1, 2 with the log, 3, 4) and the resummed Hayward functions:
        static:  E_N = d/dr[r^3 H(psi)]/3,  E_f prop. to N' H'(psi)       => N = 1, h(psi) = 2GM/r^3, f = 1 - r^2 psi
        FLRW:    E_N = +B phi^2 H(H^2 + k/a^2)  (same normalisation as n = 1, GR)  => h(H^2+k/a^2) = 8 pi G rho/3
"""
from __future__ import annotations

import json
import random
import time
from fractions import Fraction as Fr

import sympy as sp

import j_engine as E

out = {"script": "j0_reduction.py"}
t0 = time.time()

# ------------------------------------------------------------------------------------------------ (i) exact jets
rng = random.Random(20261211)


def rnd():
    return Fr(rng.randint(-900, 900), 1000)


def two_d_quantities(q0, q1, q2, p0, p1, p2):
    """2D metric jet (q0,q1,q2) and scalar jet (p0, p1[a], p2[a][b]) -> R2d, eta, tau, psi (exact)."""
    half = Fr(1, 2)
    Rm, qi = E.riemann_down(q0, q1, q2, half, Fr(1))
    det = q0[0][0] * q0[1][1] - q0[0][1] ** 2
    R2d = 2 * Rm[0][1][0][1] / det
    Gl = [[[half * (q1[e][b][c] + q1[e][c][b] - q1[b][c][e]) for c in range(2)] for b in range(2)] for e in range(2)]
    Gu = [[[sum(qi[a][e] * Gl[e][b][c] for e in range(2)) for c in range(2)] for b in range(2)] for a in range(2)]
    dd = [[p2[a][b] - sum(Gu[c][a][b] * p1[c] for c in range(2)) for b in range(2)] for a in range(2)]
    box = sum(qi[a][b] * dd[a][b] for a in range(2) for b in range(2))
    ddu = [[sum(qi[a][c] * dd[c][b] for c in range(2)) for b in range(2)] for a in range(2)]
    tau = sum(ddu[a][b] * ddu[b][a] for a in range(2) for b in range(2)) / p0 ** 2
    chi = sum(qi[a][b] * p1[a] * p1[b] for a in range(2) for b in range(2))
    return R2d, box / p0, tau, (1 - chi) / p0 ** 2


def spherical_jet():
    """random generic spherical 4D jet at theta = pi/2 in coordinates (x0, x1, theta, phi)."""
    while True:
        A, Bq, C = Fr(1) + rnd() / 3, rnd() / 3, Fr(1) + rnd() / 3
        q0 = [[-A, Bq], [Bq, C]]
        q1 = [[[rnd() for _ in range(2)] for _ in range(2)] for _ in range(2)]
        q2 = [[[[Fr(0)] * 2 for _ in range(2)] for _ in range(2)] for _ in range(2)]
        for a in range(2):
            for b in range(a, 2):
                for c in range(2):
                    v = rnd()
                    q1[a][b][c] = q1[b][a][c] = v
                for c in range(2):
                    for d in range(c, 2):
                        v = rnd()
                        q2[a][b][c][d] = q2[a][b][d][c] = q2[b][a][c][d] = q2[b][a][d][c] = v
        p0 = Fr(2) + rnd()
        p1 = [rnd(), rnd()]
        p2 = [[Fr(0)] * 2 for _ in range(2)]
        for a in range(2):
            for b in range(a, 2):
                p2[a][b] = p2[b][a] = rnd()
        break
    g0, g1, g2 = E.empty_jet(4, zero=Fr(0))
    for a in range(2):
        for b in range(2):
            g0[a][b] = q0[a][b]
            for c in range(2):
                g1[a][b][c] = q1[a][b][c]
                for d in range(2):
                    g2[a][b][c][d] = q2[a][b][c][d]
    for i in (2, 3):
        g0[i][i] = p0 ** 2
        for c in range(2):
            g1[i][i][c] = 2 * p0 * p1[c]
            for d in range(2):
                g2[i][i][c][d] = 2 * (p1[c] * p1[d] + p0 * p2[c][d])
    # sin^2(theta) at theta = pi/2: value 1, first derivative 0, second derivative -2
    g2[3][3][2][2] = -2 * p0 ** 2
    return (g0, g1, g2), (q0, q1, q2, p0, p1, p2)


res_i = []
for trial in range(6):
    j4, j2 = spherical_jet()
    R2d, eta, tau, psi = two_d_quantities(*j2)
    inv = E.invariants(*j4, Fr(1, 2), Fr(1))
    bl = E.blocks_B(inv, Fr(1))
    dB = {"P-psi": bl["P"] - psi, "Hc-eta": bl["Hc"] - eta, "T-tau": bl["T"] - tau, "K-R2d": bl["K"] - R2d}
    # paper's evaluated invariants
    Om = R2d + 2 * eta + 2 * psi
    Sig = R2d ** 2 / 4 - R2d * psi - 2 * eta ** 2 + 4 * tau + psi ** 2
    dInv = {"IR": inv["R"] - (R2d - 4 * eta + 2 * psi), "IC2": inv["W2"] - Om ** 2 / 3, "IC3": inv["W3"] - Om ** 3 / 18,
            "IZh2": inv["Z2"] - Sig, "IZh3": inv["Z3"] - (-Fr(3, 2) * R2d * eta ** 2 + 3 * R2d * tau + 3 * eta ** 2 * psi - 6 * tau * psi),
            "IR2C(=-WZZ)": -inv["WZZ"] - (-Om * ((eta ** 2 - 2 * tau) + Sig / 3)),
            "GB": inv["GB"] - (4 * psi * R2d + 8 * (eta ** 2 - tau))}
    Zt = E.Z_tower(inv, 8, Fr(1))
    dZ = {}
    for n in range(1, 9):
        z2d = ((2 * n - 4) * (2 * n - 3) * psi ** n + 2 * n * (2 * n - 4) * psi ** (n - 1) * eta + n * psi ** (n - 1) * R2d
               - 2 * n * (n - 1) * (psi ** (n - 2) if n >= 2 else 0) * (tau - eta ** 2))
        dZ[n] = Zt[n] - z2d
    ok = all(v == 0 for v in dB.values()) and all(v == 0 for v in dInv.values()) and all(v == 0 for v in dZ.values())
    res_i.append({"trial": trial, "psi": str(psi), "blocks_B_residuals": {k: str(v) for k, v in dB.items()},
                  "invariants_residuals": {k: str(v) for k, v in dInv.items()},
                  "Z_n_residuals_n1to8": {str(k): str(v) for k, v in dZ.items()}, "all_exactly_zero": ok})
    print("trial", trial, "exact zero:", ok, flush=True)
out["i_exact_rational_generic_spherical_jets"] = res_i
out["i_all_zero"] = all(r["all_exactly_zero"] for r in res_i)

# ------------------------------------------------------------------------------------------------ (ii) 4D static symbolic
t, r, th, ph = sp.symbols("t r theta phi")
Nf, ff = sp.Function("N")(r), sp.Function("f")(r)
g = sp.diag(-Nf ** 2 * ff, 1 / ff, r ** 2, r ** 2 * sp.sin(th) ** 2)
j = E.jet_from_sympy(g, [t, r, th, ph], subs={th: sp.pi / 2})
inv = E.invariants(*j, sp.Rational(1, 2), sp.Integer(1))
inv = {k: sp.cancel(sp.together(v.doit())) for k, v in inv.items()}
bl = E.blocks_B(inv, sp.Integer(1))
N1, N2, f1, f2 = Nf.diff(r), Nf.diff(r, 2), ff.diff(r), ff.diff(r, 2)
paper = {"K": -f2 - (2 * ff * N2 + 3 * f1 * N1) / Nf, "Hc": (Nf * f1 + ff * N1) / (r * Nf),
         "T": (f1 ** 2 * Nf ** 2 + 2 * ff * f1 * Nf * N1 + 2 * ff ** 2 * N1 ** 2) / (2 * r ** 2 * Nf ** 2), "P": (1 - ff) / r ** 2}
res_ii = {k: str(sp.simplify(sp.cancel(sp.together(bl[k] - paper[k])))) for k in paper}
out["ii_4D_static_blocks_minus_paper_BuildingBlocksnf"] = res_ii
print("(ii)", res_ii, flush=True)
# what is 0/0 on the one-function static ansatz N = 1
inv1 = {k: sp.simplify(v.subs(Nf, 1).doit()) for k, v in inv.items()}
Dn1 = sp.simplify(inv1["W2"] * (-inv1["WZZ"]) + 2 * inv1["Z2"] * inv1["W3"])
out["ii_one_function_ansatz_N=1"] = {"Z3": str(inv1["Z3"]), "denominator_IC2*IR2C+2*IZh2*IC3": str(Dn1),
                                      "comment": "both vanish identically for N = 1: P and K are 0/0 on any single-function static metric (Schwarzschild, Hayward); they are defined there only as a limit inside the spherical family"}
print("(ii) N=1:", out["ii_one_function_ansatz_N=1"], flush=True)

# ------------------------------------------------------------------------------------------------ (iii) reduced EL
psi_s, l = sp.symbols("psi l", positive=True)


def H_functions(kind):
    if kind == "hayward":
        H = 6 * psi_s / (1 - l ** 2 * psi_s)
        H4 = 1 - l ** 2 * psi_s / (1 - l ** 2 * psi_s) + 2 * l ** 2 * psi_s * sp.log((1 - l ** 2 * psi_s) / psi_s)
    else:
        n = kind
        H = 6 * psi_s ** n
        if n == 1:
            H4 = sp.Integer(1)
        elif n == 2:
            H4 = -psi_s - 2 * psi_s * sp.log(psi_s)  # O(l^2) part of the Hayward H4 (paper eq. for H4, expanded)
        else:
            H4 = -sp.Rational(n, n - 2) * psi_s ** (n - 1)
    H3 = sp.Rational(2, 3) * sp.diff(H, psi_s)
    H2 = H - psi_s * H3
    return sp.simplify(H2), sp.simplify(H3), H4, sp.simplify(sp.diff(H4, psi_s)), H


def reduced_L(Nq, Bq, phi, x0, x1, kind):
    """2D metric diag(-Nq^2, Bq^2), fields depend on (x0, x1)."""
    q = sp.diag(-Nq ** 2, Bq ** 2)
    qi = q.inv()
    X = [x0, x1]
    Gam = [[[sum(qi[a, e] * (sp.diff(q[e, b], X[c]) + sp.diff(q[e, c], X[b]) - sp.diff(q[b, c], X[e])) for e in range(2)) / 2
             for c in range(2)] for b in range(2)] for a in range(2)]
    dd = [[sp.diff(phi, X[a], X[b]) - sum(Gam[c][a][b] * sp.diff(phi, X[c]) for c in range(2)) for b in range(2)] for a in range(2)]
    box = sum(qi[a, a] * dd[a][a] for a in range(2))
    tau = sum(qi[a, a] * qi[b, b] * dd[a][b] ** 2 for a in range(2) for b in range(2)) / phi ** 2
    chi = sum(qi[a, a] * sp.diff(phi, X[a]) ** 2 for a in range(2))
    psi = (1 - chi) / phi ** 2
    eta = box / phi
    # 2D Ricci scalar of diag(-N^2, B^2): R = 2 K, K from the standard formula
    R2d = sp.simplify((2 / (Nq * Bq)) * (-sp.diff(sp.diff(Bq, x0) / Nq, x0) + sp.diff(sp.diff(Nq, x1) / Bq, x1)))
    R2d = -R2d  # sign fixed by the self-check below (dS2 must have positive R)
    H2, H3, H4, H4p, H = H_functions(kind)
    S = lambda e: e.subs(psi_s, psi)
    L = Nq * Bq * phi ** 2 * (S(H2) - S(H3) * eta + S(H4) * R2d + 2 * S(H4p) * (eta ** 2 - tau))
    return L, psi, H


# sign self-check of R2d: 2D de Sitter -dt^2 + e^{2t} dx^2 has R = +2 in the convention where the 2-sphere has R = +2
_t, _x = sp.symbols("_t _x")
_chk = sp.simplify(-(2 / sp.exp(_t)) * (-sp.diff(sp.diff(sp.exp(_t), _t), _t)))
out["iii_R2d_sign_check_dS2"] = str(_chk)
assert _chk == 2


def EL(L, q, xs):
    """Euler-Lagrange expression for a Lagrangian with up to second derivatives of q(xs)."""
    e = sp.diff(L, q)
    for x in xs:
        e -= sp.diff(sp.diff(L, sp.diff(q, x)), x)
    for i, x in enumerate(xs):
        for y in xs[i:]:
            e += sp.diff(sp.diff(L, sp.diff(q, x, y)), x, y)
    return e


res_iii = {}
rr, tt, k, Mm = sp.symbols("r t k M")
for kind in (1, 2, 3, 4, "hayward"):
    tic = time.time()
    # --- static: 2D metric diag(-(N^2 f), 1/f) i.e. Nq = N sqrt(f), Bq = 1/sqrt(f); vary N and f
    Ns, fs = sp.Function("N")(rr), sp.Function("f")(rr)
    L, psi, H = reduced_L(Ns * sp.sqrt(fs), 1 / sp.sqrt(fs), rr, tt, rr, kind)
    L = sp.simplify(L)
    E_N = sp.simplify(EL(L, Ns, [rr]))
    E_f = sp.simplify(EL(L, fs, [rr]))
    Hpsi = H.subs(psi_s, (1 - fs) / rr ** 2)
    target_N = sp.diff(rr ** 3 * Hpsi, rr) / 3
    target_f = Ns.diff(rr) * rr * sp.diff(H, psi_s).subs(psi_s, (1 - fs) / rr ** 2) / 3
    dN = sp.simplify(E_N - target_N)
    ratio_f = sp.simplify(E_f / target_f)
    # --- FLRW: N(t,r), B(t,r), phi(t,r) general, vary N, then put N = 1, B = a/sqrt(1-k r^2), phi = a r
    Nq, Bq, ph_ = sp.Function("N")(tt, rr), sp.Function("B")(tt, rr), sp.Function("phi")(tt, rr)
    L2, psi2, H = reduced_L(Nq, Bq, ph_, tt, rr, kind)
    EN2 = EL(L2, Nq, [tt, rr])
    a = sp.Function("a")(tt)
    bgB, bgP = a / sp.sqrt(1 - k * rr ** 2), a * rr
    EN2 = EN2.subs({Bq: bgB, ph_: bgP}).doit().subs(Nq, 1).doit()
    Hub2 = (a.diff(tt) / a) ** 2 + k / a ** 2
    target = bgB * bgP ** 2 * H.subs(psi_s, Hub2)
    # normalisation as in GR: E_N = +sqrt(q) phi^2 * 6 psi, i.e. G_tt = 3 psi (first run had the opposite sign guess; residual was exactly 2x target)
    dF = sp.simplify(sp.simplify(EN2) - target)
    res_iii[str(kind)] = {"static_E_N_minus_d_dr[r^3 H(psi)]/3": str(dN), "static_E_f_over_[N' r H'(psi)/3]": str(ratio_f),
                          "FLRW_E_N_minus_sqrt(q)phi^2_H(H^2+k/a^2)": str(dF), "seconds": round(time.time() - tic, 1)}
    print("(iii)", kind, res_iii[str(kind)], flush=True)
out["iii_reduced_EL"] = res_iii
out["iii_meaning"] = ("static: E_N = (r^3 H)'/3 = 0 and E_f ~ N' H' = 0 => N = const, H(psi) = 12M/r^3, i.e. h = H/6 = 2M/r^3 with f = 1 - r^2 psi; "
                      "FLRW: E_N = +sqrt(q) phi^2 H(H^2 + k/a^2); adding matter (delta S_m/delta N = -sqrt(-g) rho at N = 1, S_grav normalised 1/16 pi G) gives H = 16 pi G rho, "
                      "i.e. h(H^2 + k/a^2) = 8 pi G rho/3. For kind = 2 the log term of H4 is kept; for 'hayward' the resummed H_i of the paper are used.")
out["pass"] = bool(out["i_all_zero"] and all(v == "0" for v in res_ii.values())
                   and all(v["static_E_N_minus_d_dr[r^3 H(psi)]/3"] == "0" and v["FLRW_E_N_minus_sqrt(q)phi^2_H(H^2+k/a^2)"] == "0"
                           for v in res_iii.values()))
out["seconds"] = round(time.time() - t0, 1)
with open("j0_reduction.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("PASS" if out["pass"] else "NOT ALL ZERO", out["seconds"])
