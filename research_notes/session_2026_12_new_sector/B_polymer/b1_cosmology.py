#!/usr/bin/env python3
"""B1: effective LQC (mu-bar) cosmology with gamma^2 Delta = ell^2.

(a) symbolic: from H_eff = -3 v sin^2(sqrt(Delta) beta)/(8 pi G gamma^2 Delta) + rho v,
    {beta, v} = 4 pi G gamma, derive H^2 = (8 pi G/3) rho (1 - rho/rho_c),
    rho_c = 3/(8 pi G gamma^2 Delta)  -> = U_W(0) when gamma^2 Delta = ell^2.
(b) numeric bounce for radiation and dust; rho_max/rho_c.
(c) physical numbers: ell, K_max, rho_c in g/cm^3 and MeV/fm^3, BBN, today, neutron-star cores,
    deformed-algebra c_s^2 = 1 - 2 rho/rho_c (Euclidean window), c_T today.
"""
import json, math
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad

OUT = Path(__file__).resolve().parent / "b1_cosmology_results.json"

# ---------- (a) symbolic derivation ----------
G, gam, Dl, v, beta, rho = sp.symbols("G gamma Delta v beta rho", positive=True)
lam = sp.sqrt(Dl)
Heff = -3 * v * sp.sin(lam * beta) ** 2 / (8 * sp.pi * G * gam**2 * Dl) + rho * v  # rho at fixed v (constraint level)
# Hamilton eq: vdot = {v, H} = -4 pi G gamma dH/dbeta   (since {beta, v} = 4 pi G gamma)
vdot = -4 * sp.pi * G * gam * sp.diff(Heff, beta)
Hub = sp.simplify(vdot / (3 * v))
# constraint: sin^2 = rho/rho_c
rho_c = 3 / (8 * sp.pi * G * gam**2 * Dl)
s2 = sp.symbols("s2", positive=True)
H2 = sp.simplify(sp.expand_trig(Hub**2))
H2_sub = sp.simplify(H2.subs(sp.sin(lam * beta) ** 2, s2).subs(sp.cos(lam * beta) ** 2, 1 - s2))
# Do it robustly: H = sin(2x)/(2 gamma sqrt(Delta)), so H^2 = sin^2 cos^2/(gamma^2 Delta)
x = sp.symbols("x")
H_of_x = sp.sin(2 * x) / (2 * gam * lam)
check_H = sp.simplify(Hub - H_of_x.subs(x, lam * beta))
# H^2 = sin^2(2x)/(4 gamma^2 Delta) = s2 (1 - s2)/(gamma^2 Delta) with s2 = sin^2 x
H2x = (H_of_x**2).rewrite(sp.sin)
H2x_s = s2 * (1 - s2) / (gam**2 * Dl)
xs = np.linspace(0.01, 1.5, 7)
num_check = max(abs(float((H2x - H2x_s.subs(s2, sp.sin(x) ** 2)).subs({x: xv, gam: 0.7, Dl: 1.3}))) for xv in xs)
target = (8 * sp.pi * G / 3) * (rho_c * s2) * (1 - s2)  # rho = rho_c * s2
diff_H2 = sp.simplify(H2x_s - target) if num_check < 1e-14 else sp.nan
ell = sp.symbols("ell", positive=True)
rho_c_ell = sp.simplify(rho_c.subs(Dl, ell**2 / gam**2))
symbolic = {
    "Hubble_from_Hamilton_minus_sin2x_over_2gamma_sqrtDelta": str(check_H),
    "H2_minus_8piG3_rho_1_minus_rho_over_rhoc": str(diff_H2),
    "rho_c": str(rho_c),
    "rho_c_with_gamma2Delta_eq_ell2": str(rho_c_ell),
    "passes": bool(check_H == 0 and diff_H2 == 0),
}

# ---------- (b) numeric bounce, units ell = 1, G = 1 => rho_c = 3/(8 pi) ----------
RC = 3.0 / (8.0 * math.pi)


def bounce(w):
    # variables: ln a, theta = sqrt(Delta)*beta*... use H = sin(2t)/2, rho = rho_c sin^2 t, rho ~ a^{-3(1+w)}
    # theta-dot from continuity: d(sin^2)/dt = -3(1+w) H sin^2  ->  thetadot = -(3(1+w)/2) sin^2(theta)
    def rhs(t, y):
        th, lna = y
        return [-(1.5 * (1 + w)) * math.sin(th) ** 2, math.sin(2 * th) / 2.0]
    th0 = -math.asin(math.sqrt(1e-6))  # contracting, rho = 1e-6 rho_c
    sol = solve_ivp(rhs, (0, 4000), [th0, 0.0], rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.5)
    t = np.linspace(0, sol.t[-1], 400001)
    th, lna = sol.sol(t)
    rho_ = RC * np.sin(th) ** 2
    H = np.sin(2 * th) / 2
    # residual of modified Friedmann
    res = np.max(np.abs(H**2 - (8 * math.pi / 3) * rho_ * (1 - rho_ / RC)))
    # Kretschmann (flat FRW): 12[(Hdot+H^2)^2 + H^4]
    Hdot = np.gradient(H, t)
    K = 12 * ((Hdot + H**2) ** 2 + H**4)
    return {
        "w": w,
        "rho_max_over_rho_c": float(rho_.max() / RC),
        "a_min_over_a0": float(math.exp(lna.min())),
        "max_abs_friedmann_residual_ell_m2": float(res),
        "K_max_ell_m4": float(K[5:-5].max()),
        "K_at_bounce_analytic_ell_m4": float(12 * (1.5 * (1 + w)) ** 2),
        "H_changes_sign": bool(H.min() < 0 < H.max()),
    }


bounces = [bounce(0.0), bounce(1.0 / 3.0), bounce(1.0)]

# ---------- (c) physical numbers ----------
hbarc = 197.3269804  # MeV fm
MeV4_to_MeV_fm3 = 1.0 / hbarc**3
MeV_fm3_to_g_cm3 = 1.602176634e-6 / 1e-39 / (2.99792458e10) ** 2
rho_c_MeV4 = 1.05 * 859.0**4 / 4.0
rho_c_MeVfm3 = rho_c_MeV4 * MeV4_to_MeV_fm3
rho_c_gcc = rho_c_MeVfm3 * MeV_fm3_to_g_cm3
Gcgs, c = 6.67430e-8, 2.99792458e10
ell_cm = math.sqrt(3 * c**2 / (8 * math.pi * Gcgs * rho_c_gcc))
rho_sat = 0.16 * 939.565  # MeV/fm^3 (energy density at saturation)
# BBN: T = 1 MeV, g* = 10.75
rho_bbn = math.pi**2 / 30 * 10.75 * 1.0**4
# today: critical density h=0.674
rho_crit_today_gcc = 1.87834e-29 * 0.674**2
rho_gal_gcc = 1.6e-24 * 1.0  # ~1 proton/cm^3 ISM
# radiation bounce: deformed-algebra Euclidean window rho > rho_c/2 duration (units ell/c)
# x = rho/rho_c, H = sqrt(x(1-x)), xdot = -4 H x (radiation)
win = 2 * quad(lambda x: 1.0 / (4 * x * math.sqrt(x * (1 - x))), 0.5, 1.0)[0]
ell_over_c_s = ell_cm / c
phys = {
    "rho_c_MeV4": rho_c_MeV4,
    "rho_c_MeV_fm3": rho_c_MeVfm3,
    "rho_c_g_cm3": rho_c_gcc,
    "rho_c_over_nuclear_saturation": rho_c_MeVfm3 / rho_sat,
    "ell_km": ell_cm / 1e5,
    "K_max_per_km": 1.5 / (ell_cm / 1e5),
    "ell_over_c_s": ell_over_c_s,
    "BBN_T1MeV_rho_over_rho_c": rho_bbn / rho_c_MeV4,
    "BBN_dH_over_H": 0.5 * rho_bbn / rho_c_MeV4,
    "today_rho_over_rho_c": rho_crit_today_gcc / rho_c_gcc,
    "galactic_ISM_rho_over_rho_c": rho_gal_gcc / rho_c_gcc,
    "neutron_star_core_5to8_sat_rho_over_rho_c": [5 * rho_sat / rho_c_MeVfm3, 8 * rho_sat / rho_c_MeVfm3],
    "deformed_algebra": {
        "c_s2_equals": "Omega = 1 - 2 rho/rho_c (holonomy-deformed hypersurface algebra)",
        "euclidean_window_rho_gt_rho_c_over_2_duration_ell_over_c_radiation": win,
        "euclidean_window_seconds": win * ell_over_c_s,
        "c_T_minus_1_today_deformed": -(rho_crit_today_gcc / rho_c_gcc),
        "c_T_minus_1_ISM_deformed": -(rho_gal_gcc / rho_c_gcc),
    },
    "bounce_time_scale_s": ell_over_c_s,
}

res = {"symbolic": symbolic, "bounces": bounces, "physical": phys}
OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
