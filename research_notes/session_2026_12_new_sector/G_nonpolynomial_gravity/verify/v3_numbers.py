#!/usr/bin/env python3
"""Verifier, step 3: independent recomputation of the builder's numbers (own formulas, scipy only).
f = 1 - (r^2/ell^2) G(u), u = 2 M ell^2 / r^3.  GH: G = u/(1+u).  GC: G = u(1-u).  ONE: G = u(1-u)/(1+u^2)."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

OUT = Path(__file__).with_suffix(".json")
c = 299792458.0
G = 6.67430e-11
hbarc = 197.3269804
MeV = 1.602176634e-13
rho_c_MeV4 = 1.05 * 859.0 ** 4 / 4
rho_c_MeVfm3 = rho_c_MeV4 / hbarc ** 3
rho_c_SI = rho_c_MeVfm3 * MeV * 1e45 / c ** 2
ell = math.sqrt(3 * c ** 2 / (8 * math.pi * G * rho_c_SI)) / 1e3          # km
Msun = 1.32712440018e20 / c ** 2 / 1e3                                    # km
res = {"rho_c_MeV4": rho_c_MeV4, "rho_c_MeV_fm3": rho_c_MeVfm3, "rho_c_kg_m3": rho_c_SI, "ell_km": ell, "Msun_km": Msun}

GF = {"GH": lambda u: u / (1 + u), "GC": lambda u: u * (1 - u), "ONE": lambda u: u * (1 - u) / (1 + u * u), "GR": lambda u: u}


def fmet(tw, M):
    return lambda r: 1 - r * r / ell ** 2 * GF[tw](2 * M * ell ** 2 / r ** 3)


def dnum(fun, r, h=None):
    h = h or 1e-5 * r
    return (fun(r + h) - fun(r - h)) / (2 * h)


# ---- minimal masses: extremal horizon f = f' = 0.  In u: r^2 = ell^2/G(u) and d/dr[r^2 G(u)] = 0 -> 2G = 3uG'
def extremal(tw):
    g = GF[tw]
    F = lambda u: 2 * g(u) - 3 * u * dnum(g, u, 1e-7)
    us = np.linspace(1e-3, 0.999 if tw != "GH" else 50, 200001)
    v = np.array([F(u) for u in us])
    i = np.where(v[:-1] * v[1:] < 0)[0][0]
    u0 = brentq(F, us[i], us[i + 1], xtol=1e-14)
    r0 = ell / math.sqrt(g(u0))
    return u0, r0, u0 * r0 ** 3 / (2 * ell ** 2)


res["extremal"] = {}
for tw in ("GH", "GC", "ONE"):
    u0, r0, M0 = extremal(tw)
    res["extremal"][tw] = {"u": u0, "r_km": r0, "M_km": M0, "M_Msun": M0 / Msun, "M/ell": M0 / ell}
res["extremal"]["closed_forms"] = {"GH 3sqrt3/4": 3 * math.sqrt(3) / 4, "GC 8/(3sqrt3)": 8 / (3 * math.sqrt(3))}


# ---- horizons and surface gravities
def horizons(tw, Ms):
    M = Ms * Msun
    f = fmet(tw, M)
    rs = np.geomspace(1e-2, 3 * M + 20, 2000001)
    v = f(rs)
    idx = np.where(v[:-1] * v[1:] < 0)[0]
    roots = [brentq(f, rs[i], rs[i + 1], xtol=1e-13, rtol=1e-15) for i in idx]
    rm, rp = roots[-2], roots[-1]
    # analytic derivative: f' = (-2 r G + 3 r u G')/ell^2
    g = GF[tw]
    fp = lambda r: (-2 * r * g(2 * M * ell ** 2 / r ** 3) + 3 * r * (2 * M * ell ** 2 / r ** 3) * dnum(g, 2 * M * ell ** 2 / r ** 3, 1e-7 * max(1.0, 2 * M * ell ** 2 / r ** 3))) / ell ** 2
    km, kp = abs(fp(rm)) / 2, fp(rp) / 2
    return {"r_minus_km": rm, "r_plus_km": rp, "kappa_ratio": km / kp, "u_at_r_minus": 2 * M * ell ** 2 / rm ** 3,
            "efold_inner_us": 1 / km * 1e3 / c * 1e6}


res["horizons"] = {tw: {str(m): horizons(tw, m) for m in (3.0, 10.0, 62.0, 1e6)} for tw in ("GH", "GC")}

# GC: where does the vacuum solution leave the principal sheet of h? (u = 1/2, r_bp = (4 M ell^2)^(1/3))
res["GC_branch_point_static"] = {
    "statement": "h_GC(psi) = (1 - sqrt(1 - 4 ell^2 psi))/(2 ell^2) is the principal sheet only for u <= 1/2",
    "r_bp_km": {str(m): (4 * m * Msun * ell ** 2) ** (1 / 3) for m in (3.0, 10.0, 62.0, 1e6)},
    "mass above which the inner horizon is on the second sheet (M = 2 ell)": 2 * ell / Msun,
    "u_at_r_minus": {str(m): res["horizons"]["GC"][str(m)]["u_at_r_minus"] for m in (3.0, 10.0, 62.0, 1e6)},
    "u at extremal horizon": res["extremal"]["GC"]["u"],
}


# ---- Kretschmann as a function of u (own derivation by finite differences in r at fixed M)
def kretsch_l4(tw, u):
    M = 1.0
    r = (2 * M * ell ** 2 / u) ** (1 / 3)
    f = fmet(tw, M)
    h = 1e-4 * r
    f0, fpl, fmi = f(r), f(r + h), f(r - h)
    fp = (fpl - fmi) / (2 * h)
    fpp = (fpl - 2 * f0 + fmi) / h ** 2
    K = fpp ** 2 + 4 * fp ** 2 / r ** 2 + 4 * (1 - f0) ** 2 / r ** 4
    return K * ell ** 4


us = np.concatenate([np.linspace(1e-3, 20, 40001), np.geomspace(20, 1e6, 4001)])
for tw in ("GH", "ONE"):
    v = np.array([kretsch_l4(tw, u) for u in us])
    res[f"sup_ell4K_{tw}"] = {"max": float(v.max()), "argmax_u": float(us[v.argmax()]), "u->inf": float(v[-1])}
res["ell4K_GC_over_u4_at_large_u"] = kretsch_l4("GC", 1e3) / 1e12
res["ell4K_Schw_over_u2"] = kretsch_l4("GR", 0.3) / 0.09
res["GH_sup_K_km^-4"] = 24 / ell ** 4

# ---- solar system (analytic leading order, delta f = 4 M^2 ell^2 / r^4 for both towers)
GMe, GMs = 3.986004418e14 / c ** 2, 1.32712440018e20 / c ** 2            # m
lm = ell * 1e3
sol = {}
Re = 6.371e6
sol["Earth dg/g = -4u"] = -4 * 2 * GMe * lm ** 2 / Re ** 3
rg = Re + 6.42e5
sol["GP-B geodetic rel = -2u"] = -2 * 2 * GMe * lm ** 2 / rg ** 3
for nm, a, e in (("Mercury", 5.7909e10, 0.205630), ("LAGEOS-II", 1.2163e7, 0.0135)):
    p = a * (1 - e * e)
    sol[f"{nm} rel = -(4+e^2) ell^2/p^2 (own Landau perturbation derivation)"] = -(4 + e * e) * lm ** 2 / p ** 2
b = 1.6 * 6.957e8
re_, rs_ = 1.496e11, 8.43 * 1.496e11
dt = -2 * math.pi * GMs ** 2 * lm ** 2 / b ** 3       # -Int 4M^2 l^2/(b^2+x^2)^2 dx = -4M^2 l^2 * pi/(2 b^3)
sol["Cassini gamma_eff-1"] = dt / (GMs * math.log(4 * re_ * rs_ / b ** 2))
sol["Cassini u at b"] = 2 * GMs * lm ** 2 / b ** 3
res["solar"] = sol


# numerical cross-check of the precession ratio by direct quadrature in an exaggerated system
def precession(tw, M, a, e, L=None):
    global ell
    f = fmet(tw, M)
    r1, r2 = a * (1 + e), a * (1 - e)
    u1, u2 = 1 / r1, 1 / r2
    f1, f2 = f(r1), f(r2)
    L2 = (f2 - f1) / (f1 * u1 ** 2 - f2 * u2 ** 2)
    E2 = f1 * (1 + L2 * u1 ** 2)

    def integrand(chi):
        uu = (u1 + u2) / 2 + (u2 - u1) / 2 * math.cos(chi)
        P = (E2 - f(1 / uu) * (1 + L2 * uu ** 2)) / L2
        return 1 / math.sqrt(P / ((uu - u1) * (u2 - uu)))
    import mpmath as mp
    Nn = 400
    val = sum(integrand(math.pi * (k + 0.5) / Nn) for k in range(Nn)) * math.pi / Nn
    return 2 * val - 2 * math.pi


ell_save = ell
ell = 30.0
d0, d1 = precession("GR", 1.0, 1e4, 0.2), precession("GH", 1.0, 1e4, 0.2)
res["precession_formula_check"] = {"exact": (d1 - d0) / d0, "formula": -(4 + 0.04) * 900 / (1e4 * 0.96) ** 2}
ell = ell_save


# ---- light ring
def light_ring(tw, Ms):
    M = Ms * Msun
    f = fmet(tw, M)
    Veff = lambda r: -f(r) / r ** 2
    o = minimize_scalar(Veff, bounds=(2.2 * M, 4 * M), method="bounded", options={"xatol": 1e-12})
    rph = o.x
    Om = math.sqrt(f(rph)) / rph
    # Lyapunov: lambda^2 = -(r^2/f)... use lambda = sqrt(-V''/(2 tdot^2)) with V = f/r^2: lambda^2 = -(f r^2/2) d^2/dr*^2 (f/r^2) -> own form
    h = 1e-4 * rph
    W = lambda r: f(r) / r ** 2
    Wpp = (W(rph + h) - 2 * W(rph) + W(rph - h)) / h ** 2
    lam = math.sqrt(-Wpp * f(rph) ** 2 * rph ** 2 / (2 * f(rph)))      # lambda^2 = -(r^2 f/2) W''
    Om0 = 1 / (3 * math.sqrt(3) * M)
    return {"dRe": Om / Om0 - 1, "dIm": lam / Om0 - 1, "dshadow": Om0 / Om - 1, "u_ph": 2 * M * ell ** 2 / rph ** 3}


res["light_ring"] = {tw: {str(m): light_ring(tw, m) for m in (10.0, 62.0)} for tw in ("GH", "GC")}
res["light_ring_GR_selfcheck"] = light_ring("GR", 10.0)

# ---- FLRW / BBN / c_T
g1 = 10.75
x_bbn = (math.pi ** 2 / 30) * g1 * 1.0 / rho_c_MeV4
res["BBN"] = {"x": x_bbn, "GH dH/H": math.sqrt(1 / (1 + x_bbn)) - 1, "GC dH/H": math.sqrt(1 - x_bbn) - 1}
rho_crit0 = 3 * (67.4e3 / 3.0857e22) ** 2 / (8 * math.pi * G)
res["cT_today"] = {"x0 (Omega_m=0.315)": 0.315 * rho_crit0 / rho_c_SI, "c_T-1 = -3 x0 (dust)": -3 * 0.315 * rho_crit0 / rho_c_SI,
                   "with full rho_crit": -3 * rho_crit0 / rho_c_SI}
res["T_max_GC_MeV"] = {str(g): (30 * rho_c_MeV4 / (math.pi ** 2 * g)) ** 0.25 for g in (61.75, 47.5)}
res["T_cT2_zero_GH_MeV (x=1/7)"] = {str(g): (30 * rho_c_MeV4 / 7 / (math.pi ** 2 * g)) ** 0.25 for g in (61.75, 47.5)}
res["T_cT2_zero_GC_MeV (x=1/10)"] = {str(g): (30 * rho_c_MeV4 / 10 / (math.pi ** 2 * g)) ** 0.25 for g in (61.75, 47.5)}
res["GH_dS_efold_us"] = ell * 1e3 / c * 1e6
# c_T^2 on the solution from the generic formula c_T^2 = 1 + 2 Hdot h''/h' (numerical, h from G by inversion)
def cT2(tw, x, w):
    g = GF[tw]
    d1 = dnum(g, x, 1e-6)
    d2 = (g(x + 1e-4) - 2 * g(x) + g(x - 1e-4)) / 1e-8
    # y = G(x); h'(y) = 1/G'(x); h''(y) = -G''/G'^3 ; Hdot = (1/2) dy/dx * xdot/H = -(3/2)(1+w) x G'(x)   (ell = 1)
    return 1 + 2 * (-(1.5) * (1 + w) * x * d1) * (-d2 / d1 ** 3) * d1
res["cT2_checks"] = {"GH x=1/7 rad": cT2("GH", 1 / 7, 1 / 3), "GH x=0.3 rad vs (1-7x)/(1+x)": [cT2("GH", 0.3, 1 / 3), (1 - 2.1) / 1.3],
                     "GC x=0.1 rad": cT2("GC", 0.1, 1 / 3), "GC x=0.3 rad vs 1-8x/(1-2x)": [cT2("GC", 0.3, 1 / 3), 1 - 2.4 / 0.4],
                     "GH dust x=0.2 vs (1-5x)/(1+x)": [cT2("GH", 0.2, 0.0), 0.0]}

# ---- collapse (GH, E = 0 homogeneous dust): time from r_plus to rho = rho_c  (u = 1 at R_b = (2 M ell^2)^(1/3))
col = {}
for m in (3.0, 10.0, 62.0):
    M = m * Msun
    rp = res["horizons"]["GH"][str(m)]["r_plus_km"]
    Rb = (2 * M * ell ** 2) ** (1 / 3)
    tau, _ = quad(lambda R: math.sqrt((R ** 3 + 2 * M * ell ** 2) / (2 * M)) / R, Rb, rp, epsrel=1e-12)
    # bound ball released from rest at R0 = 5M
    R0 = 5 * M
    E = -R0 ** 2 * GF["GH"](2 * M * ell ** 2 / R0 ** 3) / ell ** 2
    Fb = lambda R: R * R * GF["GH"](2 * M * ell ** 2 / R ** 3) / ell ** 2 + E
    Rmin = brentq(Fb, 1e-3, Rb)
    col[str(m)] = {"tau_rplus_to_rho_c_us": tau * 1e3 / c * 1e6, "R_b_km": Rb, "E": E, "R_min_km": Rmin,
                   "rho_max/rho_c": 2 * M * ell ** 2 / Rmin ** 3, "r_minus_km": res["horizons"]["GH"][str(m)]["r_minus_km"],
                   "bounce_inside_r_minus": Rmin < res["horizons"]["GH"][str(m)]["r_minus_km"]}
col["density_efold_us (ell/3c)"] = ell * 1e3 / 3 / c * 1e6
res["collapse_GH"] = col

# ---- ONE-function illustration
g = GF["ONE"]
res["ONE"] = {"M_min_Msun": res["extremal"]["ONE"]["M_Msun"], "G'(u)=0 at": math.sqrt(2) - 1,
              "note": "post hoc (chosen after the computation); its static solution also crosses G' = 0 (branch point of h) at u = 0.414"}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
