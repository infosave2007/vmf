#!/usr/bin/env python3
"""G step 3: numbers for the two declared towers (h-class, f = 1 - (r^2/ell^2) G(u), u = 2 M ell^2/r^3):
GH: G = u/(1+u) (Hayward), GC: G = u(1-u) (qOS/LQC).  ell = 2.2017 km from rho_c = U_W(0).
Horizons, surface gravities, Kretschmann bound, solar system (Earth g, Mercury, LAGEOS-II, GP-B, Cassini),
light ring (eikonal QNM, shadow), FLRW (bounce or not), BBN, c_T today (Horndeski lift)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq

OUT = Path(__file__).with_suffix(".json")
mp.mp.dps = 60
G_N, C = 6.67430e-11, 299792458.0
HBARC, MEV_J = 197.3269804, 1.602176634e-13
GM_SUN = 1.32712440018e20
RG_SUN_KM = GM_SUN / C ** 2 / 1e3
W0, LAM = 859.0, 1.05
rho_c_MeV4 = LAM * W0 ** 4 / 4
rho_c_SI = rho_c_MeV4 / HBARC ** 3 * MEV_J * 1e45 / C ** 2            # kg/m^3
ELL_KM = math.sqrt(3 * C ** 2 / (8 * math.pi * G_N * rho_c_SI)) / 1e3
ELL = mp.mpf(ELL_KM) * 1000                                            # m

TOWERS = {
    "GH": {"G": lambda u: u / (1 + u), "dG": lambda u: 1 / (1 + u) ** 2, "d2G": lambda u: -2 / (1 + u) ** 3},
    "GC": {"G": lambda u: u * (1 - u), "dG": lambda u: 1 - 2 * u, "d2G": lambda u: -2 + 0 * u},
    "GR": {"G": lambda u: u, "dG": lambda u: 1 + 0 * u, "d2G": lambda u: 0 * u},
}


def metric(tw, M, ell):
    """f, f', f'' as functions of r (any consistent length unit)."""
    Gf, dG, d2G = TOWERS[tw]["G"], TOWERS[tw]["dG"], TOWERS[tw]["d2G"]

    def u(r):
        return 2 * M * ell ** 2 / r ** 3

    def f(r):
        return 1 - r ** 2 / ell ** 2 * Gf(u(r))

    def fp(r):
        uu = u(r)
        return (-2 * r * Gf(uu) + 3 * r * uu * dG(uu)) / ell ** 2

    def fpp(r):
        uu = u(r)                         # d/dr[r(-2G + 3 u G')], u' = -3u/r
        return (-2 * Gf(uu) + 3 * uu * dG(uu) + (-3 * uu) * (-2 * dG(uu) + 3 * dG(uu) + 3 * uu * d2G(uu))) / ell ** 2
    return f, fp, fpp, u


res = {"constants": {"ell_km": ELL_KM, "rho_c_kg_m3": rho_c_SI, "RG_sun_km": RG_SUN_KM, "ell_over_c_us": ELL_KM * 1e3 / C * 1e6}}

# ------------------------------------------------------------------ horizons, surface gravity
def horizons(tw, M_sun):
    M = M_sun * RG_SUN_KM
    f, fp, fpp, u = metric(tw, M, ELL_KM)
    rs = np.linspace(1e-3, 4 * M + 10, 400001)
    vals = f(rs)
    idx = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
    roots = [brentq(f, rs[i], rs[i + 1], xtol=1e-14, rtol=1e-14) for i in idx]
    out = {"M_sun": M_sun, "roots_km": roots}
    if len(roots) >= 2:
        rm, rp = roots[-2], roots[-1]
        km, kp = abs(fp(rm)) / 2, fp(rp) / 2
        out.update(r_minus_km=rm, r_plus_km=rp, kappa_plus_per_ell=kp * ELL_KM, kappa_minus_per_ell=km * ELL_KM,
                   ratio=km / kp, efold_inner_us=1 / km * 1e3 / C * 1e6, u_at_r_plus=float(u(rp)), u_at_r_minus=float(u(rm)))
    return out


res["M_crit_GH_Msun (3 sqrt3/4 ell)"] = 3 * math.sqrt(3) / 4 * ELL_KM / RG_SUN_KM
res["M_min_GC_Msun (8/(3 sqrt3) ell)"] = 8 / (3 * math.sqrt(3)) * ELL_KM / RG_SUN_KM
res["horizons"] = {tw: [horizons(tw, m) for m in (1.9, 2.0, 2.3, 2.6, 3.0, 5.0, 10.0, 62.0, 1e6)] for tw in ("GH", "GC")}

# Kretschmann as a function of u only: ell^4 K(u) for f = 1 - (r^2/ell^2) G(u)
def K_of_u(tw, uu):
    Gf, dG, d2G = TOWERS[tw]["G"], TOWERS[tw]["dG"], TOWERS[tw]["d2G"]
    k_thph = Gf(uu)                                   # ell^2 (1-f)/r^2
    k_tth = Gf(uu) - 1.5 * uu * dG(uu)                # -ell^2 f'/(2r)
    k_tr = Gf(uu) - 3 * uu * dG(uu) + 4.5 * uu * (dG(uu) + uu * d2G(uu)) * 1.0 - 1.5 * uu * dG(uu) * 0 \
        if False else None
    # -f''/2 * ell^2 with f'' from metric(): use the closed form
    fpp_l2 = (-2 * Gf(uu) + 3 * uu * dG(uu) + (-3 * uu) * (dG(uu) + 3 * uu * d2G(uu)))
    k_tr = -fpp_l2 / 2
    return 4 * k_tr ** 2 + 8 * k_tth ** 2 + 8 * k_tth ** 2 + 4 * k_thph ** 2


us = np.concatenate([np.linspace(0, 10, 200001), np.logspace(1, 8, 2001)])
KGH = K_of_u("GH", us)
res["Kretschmann"] = {
    "note": "ell^4 K depends on u only (so the bound is the same for every mass); K = 4 K_tr^2 + 16 K_ttheta^2 + 4 K_thetaphi^2",
    "check_Schwarzschild ell^4 K/u^2 (must be 12)": float(K_of_u("GR", 0.37) / 0.37 ** 2),
    "GH_sup_ell4K": float(KGH.max()), "GH_argmax_u": float(us[KGH.argmax()]), "GH_u_to_infinity (de Sitter 24)": float(KGH[-1]),
    "GH_sup_K_per_km4": float(KGH.max()) / ELL_KM ** 4,
    "GC_ell4K_at_u": {str(x): float(K_of_u("GC", x)) for x in (0.5, 1.0, 10.0, 1e3)},
    "GC_unbounded_as_r_to_0": True,
}

# ------------------------------------------------------------------ solar system
BODIES = {"Sun": {"GM": 1.32712440018e20, "R": 6.957e8}, "Earth": {"GM": 3.986004418e14, "R": 6.371e6}}


def apsidal_precession(tw, M, ell, a, e, N=400):
    """exact perihelion advance per orbit (rad) for a timelike geodesic of -f dt^2 + dr^2/f + r^2 dOmega between
    the turning points r = a(1 -+ e): (du/dphi)^2 = P(u) = (E^2 - f (1 + L^2 u^2))/L^2; P = (u-u1)(u2-u) Q(u),
    Delta phi = 2 Int_0^pi dchi / sqrt(Q(u(chi))) (trapezoid, spectrally convergent)."""
    f, fp, fpp, u = metric(tw, M, ell)
    r1, r2 = a * (1 + e), a * (1 - e)
    u1, u2 = 1 / r1, 1 / r2
    f1, f2 = f(r1), f(r2)
    L2 = (f2 - f1) / (f1 * u1 ** 2 - f2 * u2 ** 2)
    E2 = f1 * (1 + L2 * u1 ** 2)
    tot = mp.mpf(0)
    for k in range(N):
        chi = mp.pi * (k + mp.mpf(1) / 2) / N
        uu = (u1 + u2) / 2 + (u2 - u1) / 2 * mp.cos(chi)
        P = (E2 - f(1 / uu) * (1 + L2 * uu ** 2)) / L2
        Q = P / ((uu - u1) * (u2 - uu))
        tot += 1 / mp.sqrt(Q)
    return 2 * tot * mp.pi / N - 2 * mp.pi


def solar_tests(tw):
    out = {}
    # formula check in an exaggerated system (geometric units): relative shift vs -(4 + e^2) ell^2/p^2
    Mx, ax, ex, lx = mp.mpf(1), mp.mpf(10000), mp.mpf("0.2"), mp.mpf(30)
    d_gr = apsidal_precession("GR", Mx, lx, ax, ex)
    d_tw = apsidal_precession(tw, Mx, lx, ax, ex)
    px = ax * (1 - ex ** 2)
    out["formula_check_exaggerated"] = {"exact (d - d_GR)/d_GR": float((d_tw - d_gr) / d_gr),
                                         "leading formula -(4+e^2) ell^2/p^2": float(-(4 + ex ** 2) * lx ** 2 / px ** 2),
                                         "GR exact / (6 pi M/p)": float(d_gr / (6 * mp.pi * Mx / px))}
    for nm, body, a, e in (("Mercury", "Sun", 5.7909e10, 0.205630), ("LAGEOS-II", "Earth", 1.2163e7, 0.0135)):
        M = mp.mpf(BODIES[body]["GM"]) / C ** 2
        d_gr = apsidal_precession("GR", M, ELL, mp.mpf(a), mp.mpf(e))
        d_tw = apsidal_precession(tw, M, ELL, mp.mpf(a), mp.mpf(e))
        p = a * (1 - e ** 2)
        out[nm] = {"GR_advance_rad_per_orbit": float(d_gr), "rel_shift_exact": float((d_tw - d_gr) / d_gr),
                   "rel_shift_leading": float(-(4 + e ** 2) * ELL ** 2 / mp.mpf(p) ** 2), "u_at_a": float(2 * M * ELL ** 2 / mp.mpf(a) ** 3)}
    # GP-B geodetic precession (642 km polar orbit): angle per orbit 2 pi (1 - sqrt(f - r f'/2))
    M = mp.mpf(BODIES["Earth"]["GM"]) / C ** 2
    rg = mp.mpf(6.371e6 + 6.42e5)
    geo = {}
    for t_ in ("GR", tw):
        f, fp, fpp, u = metric(t_, M, ELL)
        geo[t_] = 2 * mp.pi * (1 - mp.sqrt(f(rg) - rg * fp(rg) / 2))
    orbits_per_year = 365.25 * 86400 / (2 * math.pi * math.sqrt(float(rg) ** 3 / BODIES["Earth"]["GM"]))
    out["GP-B_geodetic"] = {"GR_mas_per_year": float(geo["GR"]) * orbits_per_year * 180 / math.pi * 3600e3,
                            "rel_shift": float((geo[tw] - geo["GR"]) / geo["GR"]), "u": float(2 * M * ELL ** 2 / rg ** 3),
                            "ell2/r2 (killed scaling, for comparison)": float(ELL ** 2 / rg ** 2)}
    # Earth-surface gravity: proper acceleration of a static observer f'/(2 sqrt f)
    Re = mp.mpf(BODIES["Earth"]["R"])
    acc = {}
    for t_ in ("GR", tw):
        f, fp, fpp, u = metric(t_, M, ELL)
        acc[t_] = fp(Re) / (2 * mp.sqrt(f(Re)))
    out["Earth_surface_gravity"] = {"rel_shift": float((acc[tw] - acc["GR"]) / acc["GR"]), "u": float(2 * M * ELL ** 2 / Re ** 3),
                                    "leading -4u": float(-4 * 2 * M * ELL ** 2 / Re ** 3)}
    # Cassini: Shapiro delay, straight-line first order in delta f = f - f_Schw (one way, b = 1.6 R_sun)
    Ms = mp.mpf(BODIES["Sun"]["GM"]) / C ** 2
    b = mp.mpf(1.6 * BODIES["Sun"]["R"])
    fS, *_ = metric("GR", Ms, ELL)
    fT, *_ = metric(tw, Ms, ELL)
    re_, rs_ = mp.mpf(1.496e11), mp.mpf(8.43 * 1.496e11)
    # d t = dl [1/f] to first order along the straight path (dominant term); delta t = -Int delta f dl
    dt = -mp.quad(lambda l: fT(mp.sqrt(b ** 2 + l ** 2)) - fS(mp.sqrt(b ** 2 + l ** 2)), [-re_, 0, rs_])
    gr_gamma_part = 2 * Ms * mp.log(4 * re_ * rs_ / b ** 2)          # one-way delay = (1+gamma) M ln(...): d/d gamma = M ln
    out["Cassini"] = {"delta_t_one_way_m": float(dt), "analytic -2 pi M^2 ell^2/b^3": float(-2 * mp.pi * Ms ** 2 * ELL ** 2 / b ** 3),
                      "GR_one_way_delay_m": float(gr_gamma_part), "gamma_eff_minus_1": float(dt / (Ms * mp.log(4 * re_ * rs_ / b ** 2))),
                      "u_at_b": float(2 * Ms * ELL ** 2 / b ** 3)}
    out["pass_C3_solar"] = bool(abs(out["Cassini"]["gamma_eff_minus_1"]) < 2.3e-5 and abs(out["Mercury"]["rel_shift_exact"]) < 1e-4
                               and abs(out["GP-B_geodetic"]["rel_shift"]) < 2.8e-3 and abs(out["LAGEOS-II"]["rel_shift_exact"]) < 2e-2
                               and abs(out["Earth_surface_gravity"]["rel_shift"]) < 1e-9)
    return out


res["solar_system"] = {tw: solar_tests(tw) for tw in ("GH", "GC")}

# ------------------------------------------------------------------ light ring: eikonal QNM and shadow
def light_ring(tw, M_sun):
    M = mp.mpf(M_sun) * RG_SUN_KM
    f, fp, fpp, u = metric(tw, M, mp.mpf(ELL_KM))
    rph = mp.findroot(lambda r_: 2 * f(r_) - r_ * fp(r_), 3 * M)
    Om = mp.sqrt(f(rph)) / rph
    lyap = mp.sqrt(f(rph) * (2 * f(rph) - rph ** 2 * fpp(rph)) / (2 * rph ** 2))
    Om0 = 1 / (3 * mp.sqrt(3) * M)
    return {"M_sun": M_sun, "r_ph/M": float(rph / M), "u_at_r_ph": float(u(rph)), "dOmega/Omega (Re omega)": float(Om / Om0 - 1),
            "dlambda/lambda (Im omega)": float(lyap / Om0 - 1), "d b_c/b_c (shadow)": float(Om0 / Om - 1)}


res["light_ring"] = {tw: [light_ring(tw, m) for m in (3.0, 10.0, 62.0, 4.3e6, 6.5e9)] for tw in ("GH", "GC")}
res["light_ring_note"] = ("eikonal (geodesic) estimate only; gravitational perturbations of the modified theory are not computed. "
                          "Leading shifts: dOmega/Omega = +u(3M)/2... numerically ~ ell^2/(27 M^2) scale; 10 Msun: ~1e-3.")

# ------------------------------------------------------------------ FLRW
gs = 61.75
x_of_T = lambda T, g: (math.pi ** 2 / 30) * g * T ** 4 / rho_c_MeV4
flrw = {}
for tw, Gx, dG in (("GH", lambda x: x / (1 + x), None), ("GC", lambda x: x * (1 - x), None)):
    xs = np.array([1e-3, 0.1, 1 / 7, 0.5, 1.0, 2.0, 10.0, 1e3])
    flrw[tw] = {"ell^2 H^2 at x": {str(x): float(Gx(x)) for x in xs}}
flrw["GH"].update({
    "bounce": False,
    "behaviour": "H^2 ell^2 = x/(1+x) -> 1: no H = 0 at finite density; past-asymptotic de Sitter with H = c/ell (e-fold time ell/c)",
    "efold_time_us": ELL_KM * 1e3 / C * 1e6,
    "C1": "FAIL (limiting curvature, no bounce)",
    "tensor_gradient_instability_threshold_x (Horndeski lift)": {"radiation": 1 / 7, "dust": 1 / 5},
    "T_at_x=1/7_MeV": {"g*=61.75": (30 * rho_c_MeV4 / 7 / (math.pi ** 2 * 61.75)) ** 0.25, "g*=47.5": (30 * rho_c_MeV4 / 7 / (math.pi ** 2 * 47.5)) ** 0.25},
})
flrw["GC"].update({
    "bounce": True, "rho_B/rho_c - 1": 0.0,
    "Hdot_at_bounce_ell^2 (radiation)": 1.5 * (4 / 3), "T_max_MeV": {"g*=61.75": (30 * rho_c_MeV4 / (math.pi ** 2 * 61.75)) ** 0.25,
                                                                   "g*=47.5": (30 * rho_c_MeV4 / (math.pi ** 2 * 47.5)) ** 0.25},
    "branch_point": "H^2 is maximal at x = 1/2 where h'(H^2) diverges; for 1/2 < x <= 1 the solution is on the second sheet of h (h' < 0)",
    "C1": "bounce at rho_c exactly, but only by continuing h through its branch point",
    "tensor_gradient_instability_threshold_x (Horndeski lift)": {"radiation": 0.1, "dust": 0.125},
    "tensor_ghost_window_x": [0.5, 1.0],
})
x_bbn = x_of_T(1.0, 10.75)
flrw["BBN"] = {"x(T=1 MeV, g*=10.75)": x_bbn, "GH dH/H": 0.5 * (1 / (1 + x_bbn) - 1), "GC dH/H": 0.5 * (-x_bbn)}
rho_crit0 = 3 * (67.4e3 / 3.0857e22) ** 2 / (8 * math.pi * G_N)
x0 = 0.315 * rho_crit0 / rho_c_SI
flrw["c_T_today (Horndeski lift)"] = {"x_matter_today": x0, "GH c_T - 1": -3 * x0 / (1 + x0), "GC c_T - 1": -3 * x0 / (1 - 2 * x0)}
res["FLRW"] = flrw

# ------------------------------------------------------------------ gate table (cross-check of the anchor map)
def u_at(GM, r_m):
    return 2 * GM / C ** 2 * float(ELL) ** 2 / r_m ** 3


res["gate_u"] = {"Earth_surface": u_at(3.986004418e14, 6.371e6), "GP-B": u_at(3.986004418e14, 7.013e6),
                 "LAGEOS-II": u_at(3.986004418e14, 1.2163e7), "Sun_surface": u_at(1.32712440018e20, 6.957e8),
                 "NS_surface_1.4_12km": u_at(1.4 * GM_SUN, 1.2e4), "horizon_10Msun": u_at(10 * GM_SUN, 2 * 10 * RG_SUN_KM * 1e3),
                 "horizon_62Msun": u_at(62 * GM_SUN, 2 * 62 * RG_SUN_KM * 1e3)}
OUT.write_text(json.dumps(res, indent=1, default=float))
for k in ("M_crit_GH_Msun (3 sqrt3/4 ell)", "M_min_GC_Msun (8/(3 sqrt3) ell)", "Kretschmann", "FLRW", "gate_u"):
    print(k, json.dumps(res[k], default=float)[:1500])
for tw in ("GH", "GC"):
    print(tw, "solar", json.dumps(res["solar_system"][tw], default=float))
    print(tw, "LR", json.dumps(res["light_ring"][tw], default=float))
    for h in res["horizons"][tw]:
        print(tw, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items() if k != "roots_km"})
