#!/usr/bin/env python3
"""F_w_gauss_bonnet step 5 (C1, C4-a, C4-b, C5, C6): flat FLRW with the W-GB sector.

Units for numerics: ell = 1, rho_c = 1, kappa = 3 (H^2 = x in GR, x = rho/rho_c).
Minisuperspace: L = -3 a adot^2/(kappa N) + a^3 (eps_c phidot^2/(2N) - N U) - 8 f'(phi) phidot adot^3/N^3 - N a^3 rho_m(a).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

OUT = Path(__file__).with_suffix(".json")
res: dict = {}

# ----------------------------------------------------------------------------- background equations (symbolic)
t = sp.symbols("t", positive=True)
kap, epsc = sp.symbols("kappa epsilon_c", positive=True)
a = sp.Function("a")(t)
N = sp.Function("N")(t)
phi = sp.Function("phi")(t)
f = sp.Function("f")
U = sp.Function("U")
rho_m = sp.Function("rho_m")
L = -3 * a * a.diff(t) ** 2 / (kap * N) + a ** 3 * (epsc * phi.diff(t) ** 2 / (2 * N) - N * U(phi)) - 8 * sp.diff(f(phi), t) * a.diff(t) ** 3 / N ** 3 - N * a ** 3 * rho_m(a)


def EL(fn):
    return sp.diff(L, fn) - sp.diff(sp.diff(L, fn.diff(t)), t)


H, Hd, fd, fdd, X = sp.symbols("H Hdot fdot fddot X", real=True)
con = sp.simplify((sp.diff(L, N)).subs(N, 1).doit() / a ** 3)
E_a = sp.simplify(EL(a).subs(N, 1).doit() / (3 * a ** 2))
res["Friedmann"] = "3H^2/kappa = rho_m + eps_c phidot^2/2 + U - 24 H^3 fdot ; raw: " + str(sp.simplify(con)) + " = 0"
# pressure: d(a^3 rho_m)/da = -3 a^2 p_m  -> rho_m + a rho_m'/3 = -p_m
res["acceleration_equation_raw"] = str(E_a) + " = 0  (with rho_m + a rho_m'(a)/3 = -p_m)"

# ----------------------------------------------------------------------------- tensor modes: direct second-order check
xx, yy, zz = sp.symbols("x y z")
h = sp.Function("h")(t, zz)
ee = sp.symbols("e")
af = sp.Function("a")(t)
ff = sp.Function("F")(t)  # f(phi(t))
tensor = {}


def curvature_invariants(g, Xc):
    n = len(Xc)
    gi = g.inv()
    Gam = [[[sum(gi[a_, d] * (sp.diff(g[d, b_], Xc[c]) + sp.diff(g[d, c], Xc[b_]) - sp.diff(g[b_, c], Xc[d])) for d in range(n)) / 2
             for c in range(n)] for b_ in range(n)] for a_ in range(n)]

    def riem(a_, b_, c, d):
        e = sp.diff(Gam[a_][b_][d], Xc[c]) - sp.diff(Gam[a_][b_][c], Xc[d])
        e += sum(Gam[a_][c][k] * Gam[k][b_][d] - Gam[a_][d][k] * Gam[k][b_][c] for k in range(n))
        return e
    Rup = [[[[riem(a_, b_, c, d) for d in range(n)] for c in range(n)] for b_ in range(n)] for a_ in range(n)]
    Rdn = [[[[g[a_, a_] * Rup[a_][b_][c][d] for d in range(n)] for c in range(n)] for b_ in range(n)] for a_ in range(n)]
    Ric = sp.Matrix(n, n, lambda b_, d: sum(Rup[a_][b_][a_][d] for a_ in range(n)))
    gid = [1 / g[i, i] for i in range(n)]
    Rs = sum(gid[i] * Ric[i, i] for i in range(n))
    K = sum(Rdn[a_][b_][c][d] ** 2 * gid[a_] * gid[b_] * gid[c] * gid[d] for a_ in range(n) for b_ in range(n) for c in range(n) for d in range(n))
    R2 = sum(Ric[a_, b_] ** 2 * gid[a_] * gid[b_] for a_ in range(n) for b_ in range(n))
    return Rs, Rs ** 2 - 4 * R2 + K


g = sp.diag(-1, af ** 2 * sp.exp(ee * h), af ** 2 * sp.exp(-ee * h), af ** 2)
Rs, GBv = curvature_invariants(g, [t, xx, yy, zz])
Lt = af ** 3 * (Rs / (2 * kap) + ff * GBv)
L2 = sp.expand(sp.simplify(sp.diff(Lt, ee, 2).subs(ee, 0) / 2))
# Euler-Lagrange with second derivatives
ht, hz, htt, hzz, htz = h.diff(t), h.diff(zz), h.diff(t, 2), h.diff(zz, 2), h.diff(t, zz)
EOM = (sp.diff(L2, h) - sp.diff(sp.diff(L2, ht), t) - sp.diff(sp.diff(L2, hz), zz)
       + sp.diff(sp.diff(L2, htt), t, 2) + sp.diff(sp.diff(L2, hzz), zz, 2) + sp.diff(sp.diff(L2, htz), t, zz))
EOM = sp.expand(sp.simplify(EOM))
c_tt = sp.simplify(EOM.coeff(h.diff(t, 2)))
c_zz = sp.simplify(EOM.coeff(h.diff(zz, 2)))
higher = [sp.simplify(EOM.coeff(dd)) for dd in (h.diff(t, 3), h.diff(t, 4), h.diff(zz, 4), h.diff(t, 2, zz, 2), h.diff(t, 1, zz, 2))]
Hs = af.diff(t) / af
GT = sp.simplify(-c_tt / af ** 3 * 2)       # EOM = -(1/2) d/dt(a^3 G_T hdot) + (1/2) a F_T h_zz  (normalisation L2 = (a^3/4)[G_T hdot^2 - F_T h_z^2/a^2] for this h)
FT = sp.simplify(c_zz / af * 2)
tensor["G_T_minus_(1/kappa + 8 H fdot)"] = str(sp.simplify(GT - (1 / kap + 8 * Hs * ff.diff(t))))
tensor["F_T_minus_(1/kappa + 8 fddot)"] = str(sp.simplify(FT - (1 / kap + 8 * ff.diff(t, 2))))
tensor["higher_derivative_coefficients_(h_ttt, h_tttt, h_zzzz, h_ttzz, h_tzz)"] = [str(x) for x in higher]
res["tensor_direct"] = tensor
res["tensor_result"] = "G_T = 1/kappa + 8 H fdot, F_T = 1/kappa + 8 fddot, c_T^2 = F_T/G_T (for L = R/(2 kappa) + f GB, signature -+++)"

# ----------------------------------------------------------------------------- scalar sector: Horndeski quantities from the constraint
# E(H, X) = eps_c X + U - 3H^2/kappa - 24 H^3 f' sqrt(2X) (= -rho_m);  Theta = -(1/6) dE/dH,  Sigma = X dE/dX + (H/2) dE/dH
fp, Uv, beta = sp.symbols("fprime U beta", real=True)
Xs = sp.symbols("X", positive=True)
Hh = sp.symbols("H", positive=True)
E = epsc * Xs + Uv - 3 * Hh ** 2 / kap - 24 * Hh ** 3 * fp * sp.sqrt(2 * Xs)
Theta = sp.simplify(-sp.diff(E, Hh) / 6)
Sigma = sp.simplify(Xs * sp.diff(E, Xs) + Hh * sp.diff(E, Hh) / 2)
GT_s = 1 / kap + 8 * Hh * fp * sp.sqrt(2 * Xs)
GS = sp.simplify(Sigma * GT_s ** 2 / Theta ** 2 + 3 * GT_s)
# in terms of beta = 8 kappa H fdot
GS_beta = sp.simplify(GS.subs(fp, beta / (8 * kap * Hh * sp.sqrt(2 * Xs))))
res["G_S(beta)"] = str(sp.factor(GS_beta))
res["G_S_check_quintessence(f'=0)"] = str(sp.simplify(GS.subs(fp, 0)))  # eps_c X/H^2
res["G_S_ratio_mixing_to_canonical_at_small_beta"] = str(sp.simplify(sp.series(GS, fp, 0, 3).removeO().coeff(fp, 2) * fp ** 2 / (epsc * Xs / Hh ** 2)))  # 96 kappa f'^2 H^4/eps_c

# F_S with matter on an exact power-law background H = p/t in the eps_c -> 0 (tracking, F(GB)) limit, ell = 1, kappa = 3, rho_c = 1
p_, s_ = sp.symbols("p s", positive=True)
Ht = p_ / t
at = t ** p_
g_t = s_ * Ht ** 2 * (sp.diff(Ht, t) + Ht ** 2)          # g = s GB/24
q_t = 1 - g_t                                           # tracking w^2
kf = -(s_ / 4) * q_t                                    # kappa f (ell = 1)
kap_v = 3
fT = kf / kap_v
GTt = 1 / kap_v + 8 * Ht * sp.diff(fT, t)
FTt = 1 / kap_v + 8 * sp.diff(fT, t, 2)
Thetat = Ht / kap_v + 12 * Ht ** 2 * sp.diff(fT, t)
Sigmat = -3 * Ht ** 2 / kap_v - 48 * Ht ** 3 * sp.diff(fT, t)   # eps_c -> 0
GSt = sp.simplify(Sigmat * GTt ** 2 / Thetat ** 2 + 3 * GTt)
# (rho_m + p_m) from the exact background equations: Friedmann rho_m = 3H^2/kappa - U + 24 H^3 fdot ; p_m from continuity
Ut = (q_t - 1) ** 2                                      # U/rho_c
rho_t = 3 * Ht ** 2 / kap_v - Ut + 24 * Ht ** 3 * sp.diff(fT, t)
# the scalar (tracking) equation holds, so matter is separately conserved: rho_m' + 3H(rho_m + p_m) = 0
rpp = sp.simplify(-sp.diff(rho_t, t) / (3 * Ht))
FSt = sp.simplify(sp.diff(at * GTt ** 2 / Thetat, t) / at - FTt - rpp * GTt ** 2 / (2 * Thetat ** 2))
cs2 = sp.simplify(FSt / GSt)
res["c_s^2_exact_power_law"] = str(sp.factor(cs2))
tau = sp.symbols("tau", positive=True)
lim = sp.limit(cs2, t, sp.oo)
res["c_s^2_small_coupling_limit(p)"] = str(sp.factor(lim))
res["c_s^2_radiation (p=1/2)"] = str(sp.nsimplify(lim.subs(p_, sp.Rational(1, 2))))
res["c_s^2_matter (p=2/3)"] = str(sp.nsimplify(lim.subs(p_, sp.Rational(2, 3))))
res["compare_1+2Hdot/H^2 (p)"] = str(sp.simplify(1 - 2 / p_))
res["G_S_leading_power_law"] = str(sp.factor(sp.series(GSt, t, sp.oo, 14).removeO())) if False else str(sp.factor(sp.limit(GSt * t ** 10, t, sp.oo))) + " / t^10"
# effective mass of the scalar mode: M^2 = 2/(s^2 x^2) (ell = 1) -> unstable band k_phys > M/sqrt|c_s^2|
res["scalar_mode_mass"] = "M^2 = U''/(kinetic normalisation) = 2/(s^2 x^2 ell^2) in the mixing-dominated regime (x >> sqrt(eps_kin/8)/s = 7e-20/s)"

# ----------------------------------------------------------------------------- numbers: BBN, c_T today
HBARC = 197.3269804
rho_c = 1.05 * 859.0 ** 4 / 4
num = {}
for gst, T in ((10.75, 1.0), (10.75, 0.1), (61.75, 150.0), (61.75, 289.6)):
    x = math.pi ** 2 / 30 * gst * T ** 4 / rho_c
    num[f"T={T} MeV, g*={gst}"] = {"x": x, "g = -s x^2 (s=1)": -x ** 2, "delta W/W0": x ** 2 / 2, "beta=16 s^2 x^3": 16 * x ** 3,
                                  "delta H/H = -7.5 s^2 x^3": -7.5 * x ** 3}
res["radiation_era_tracking"] = num
res["BBN_delta_H_over_H_s=1"] = num["T=1.0 MeV, g*=10.75"]["delta H/H = -7.5 s^2 x^3"]
H0 = 67.4e3 / 3.0857e22
ell_m = 2201.6727557685685
H0l = H0 * ell_m / 2.99792458e8
# today: Hdot = -(3/2) Omega_m H^2 ; g = s H^2 (Hdot + H^2) ell^4
Om = 0.315
g0 = H0l ** 4 * (1 - 1.5 * Om)
res["today"] = {"H0_ell_over_c": H0l, "g_today_s=1": g0, "w^2-1": -g0,
                "|c_T^2-1| ~ |8 kappa (fddot - H fdot)| ~ 2 s^2 (H0 ell)^6 O(1)": 2 * H0l ** 6 * 10,
                "C5_bound": 1e-15}

# ----------------------------------------------------------------------------- fate of the tracking branch at high density
# ODE (eps_c -> 0, unmelted): H^2 (1 + 2 s H gdot) = x + g^2 ; g = s H^2 (Hdot + H^2) ; xdot = -3(1+w) H x
def evolve(wm, s, x0, direction=-1.0, x_stop=50.0):
    H0_ = math.sqrt(x0)
    Hd0 = -1.5 * (1 + wm) * x0
    g0_ = s * x0 * (Hd0 + x0)

    def rhs(tt, y):
        x, Hc, g = y
        Hd = g / (s * Hc ** 2) - Hc ** 2
        gd = ((x + g * g) / Hc ** 2 - 1) / (2 * s * Hc)
        return [-3 * (1 + wm) * Hc * x, Hd, gd]

    ev = [lambda tt, y: y[1] - 1e-4, lambda tt, y: y[0] - x_stop, lambda tt, y: abs(y[2]) - 50.0, lambda tt, y: y[2] - 1.0]
    for e_ in ev:
        e_.terminal = True
    sol = solve_ivp(rhs, (0.0, direction * 400.0 / H0_), [x0, H0_, g0_], method="Radau", rtol=1e-10, atol=1e-13, events=ev, dense_output=True)
    why = "end of range"
    for i, nm in enumerate(("H -> 0", "x_stop", "|g| > 50", "g = 1 (melt)")):
        if sol.t_events[i].size:
            why = nm
    xs = np.array(sol.y[0])
    Hs_ = np.array(sol.y[1])
    gs = np.array(sol.y[2])
    samples = []
    for xv in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 2.0, 5.0, 20.0):
        i = int(np.argmin(np.abs(xs - xv)))
        if abs(xs[i] - xv) < 0.05 * xv:
            samples.append({"x": float(xs[i]), "H^2/x": float(Hs_[i] ** 2 / xs[i]), "g": float(gs[i]), "w^2": float(1 - gs[i])})
    return {"w_matter": wm, "s": s, "x0": x0, "stop": why, "x_end": float(xs[-1]), "H_end": float(Hs_[-1]), "g_end": float(gs[-1]),
            "x_max": float(xs.max()), "min_H": float(Hs_.min()), "H_changed_sign": bool(np.any(Hs_ < 0)), "status": int(sol.status), "samples": samples}


fate = {}
for wm, nm in ((1 / 3, "radiation (expanding universe, integrated backwards in time)"), (0.0, "dust (= homogeneous dust collapse, time reversed)")):
    for s in (0.5, 1.0, 2.0, 4.0):
        runs = []
        for x0 in (0.02, 0.05):
            try:
                runs.append(evolve(wm, s, x0))
            except Exception as ex:  # noqa: BLE001
                runs.append({"x0": x0, "error": repr(ex)})
        fate[f"{nm}, s={s}"] = runs
res["fate_of_tracking_branch"] = fate
res["no_bounce"] = "Friedmann constraint at H = 0: rho_m + phidot^2/2 + U = 0 -> impossible for rho_m > 0 (f1_symbolic). C1 = FAIL for every s and every f(W)."

OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
