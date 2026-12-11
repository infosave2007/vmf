#!/usr/bin/env python3
"""'3D-printer' picture of time in NVG: layers = cuscuton slices, nozzle = unit time vector.

Bridge to established physics:
  * cuscuton EOM  <=>  the mean extrinsic curvature K of each constant-chi layer is fixed
    locally by V'(chi)  (in FLRW: K = 3H; repo residual 'potential_gradient_from_parametrization')
  * limiting curvature: in the NVG bounce H <= H_max = c/(2 ell), so |K| <= 3c/(2 ell)
  * inside black holes, maximal layers (K ~ 0) cannot enter the trapped core: they pile up
    on a limit surface d(r^4 f)/dr = 0  (Schwarzschild: r = 3M/2, Estabrook et al. 1973)
  * bounds on discrete layers (photon dispersion) and on a preferred frame (PPN, GW170817)
Output: printer_layers_bridge.json next to this file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import brentq

C = 299_792_458.0
G = 6.67430e-11
HBAR = 1.054571817e-34
M_SUN = 1.98847e30
GEV_J = 1.602176634e-10
MEV_J = 1.602176634e-13
HBARC_MEV_M = 197.3269804e-15
E_PL_GEV = math.sqrt(HBAR * C**5 / G) / GEV_J
T_P = math.sqrt(HBAR * G / C**5)
MPC = 3.085677581e22
H0 = 67.4e3 / MPC

RHO_C = 1.05 * 859.0**4 / 4.0 / HBARC_MEV_M**3 * MEV_J            # J/m^3
ELL = math.sqrt(3.0 * C**4 / (8.0 * math.pi * G * RHO_C))
out: dict = {"ell_km": ELL / 1e3}

# 1. cuscuton EOM is a statement about layer curvature (symbolic check in FLRW)
t = sp.symbols("t", real=True)
a = sp.Function("a", positive=True)(t)
chi = sp.Function("chi")(t)
mu2, Vp = sp.symbols("mu2 Vprime", real=True)
# L = sqrt(-g) [ -mu2 sqrt(2X) - V(chi) ],  X = chi_dot^2/2, chi_dot > 0
lag = a**3 * (-mu2 * sp.diff(chi, t))                 # sqrt(2X) = chi_dot
eom = sp.diff(sp.diff(lag, sp.diff(chi, t)), t) + a**3 * Vp   # d/dt dL/dchidot - dL/dchi, dL/dchi = -a^3 V'
eom = sp.simplify(eom / a**3)
H = sp.diff(a, t) / a
out["cuscuton_eom_flrw"] = str(sp.simplify(eom.subs(sp.diff(a, t), H * a)))
out["layer_mean_curvature_K"] = "K = nabla_mu u^mu = 3H for comoving layers; EOM: -3 mu2 H + V' = 0, i.e. K = V'/mu2"

# 2. limiting layer curvature from the bounce H^2 = (8 pi G/3) rho (1 - rho/rho_c)
h_max = C / (2.0 * ELL)
out["limiting_curvature"] = {
    "H_max_per_s": h_max,
    "K_max_per_s": 3.0 * h_max,
    "K_max_length_scale_km": C / (3.0 * h_max) / 1e3,
    "K_today_per_s": 3.0 * H0,
    "K_today_over_K_max": H0 / h_max,
    "bounce_duration_1_over_Hmax_us": 1e6 / h_max,
}

# 3. where the layers stop inside a black hole (maximal slicing limit surface)
def f_hayward(r, rs, ell):
    return 1.0 - rs * r**2 / (r**3 + rs * ell**2)

def limit_surface(m_kg: float, ell: float) -> dict:
    rs = 2.0 * G * m_kg / C**2
    g = lambda r: r**4 * f_hayward(r, rs, ell)            # noqa: E731
    dg = lambda r: (g(r * (1 + 1e-7)) - g(r * (1 - 1e-7))) / (2e-7 * r)  # noqa: E731
    # horizons
    rr = np.geomspace(1e-4 * ell, 10 * rs, 200_001)
    ff = f_hayward(rr, rs, ell)
    sign = np.where(np.diff(np.sign(ff)) != 0)[0]
    if len(sign) < 2:
        return {"M_Msun": m_kg / M_SUN, "trapped_region": False}
    r_minus = brentq(lambda r: f_hayward(r, rs, ell), rr[sign[0]], rr[sign[0] + 1])
    r_plus = brentq(lambda r: f_hayward(r, rs, ell), rr[sign[-1]], rr[sign[-1] + 1])
    r_lim = brentq(dg, r_minus * (1 + 1e-9), r_plus * (1 - 1e-9))
    return {
        "M_Msun": m_kg / M_SUN, "r_s_km": rs / 1e3, "r_minus_km": r_minus / 1e3,
        "r_plus_km": r_plus / 1e3, "r_limit_km": r_lim / 1e3, "r_limit_over_r_s": r_lim / rs,
        "schwarzschild_limit_over_r_s": 0.75,
        "core_never_reached_by_maximal_layers": r_lim > r_minus,
    }

out["layers_inside_black_holes"] = [limit_surface(m * M_SUN, ELL) for m in (1.95, 2.2, 3.0, 10.0, 4.3e6)]
out["layers_inside_black_holes_schwarzschild_check"] = limit_surface(10 * M_SUN, 1e-9)

# 4. how thin could the layers be? (time-lattice photon dispersion vs LIV bounds)
# A symmetric time lattice of step tau gives delta v/c ~ (E tau/hbar)^2/24 (even orders only).
# LHAASO GRB 221009A (PRL 133, 071501, 2024): quadratic E_QG,2 > 6e-8 E_Pl, with
# delta v/c = (3/2)(E/E_QG2)^2  ->  tau < 6 hbar / E_QG2.
e_qg2 = 6e-8 * E_PL_GEV
tau_max = 6.0 * HBAR / (e_qg2 * GEV_J)
out["layer_thickness_bound"] = {
    "E_Pl_GeV": E_PL_GEV, "E_QG2_GeV": e_qg2, "tau_max_s": tau_max,
    "tau_max_over_t_Planck": tau_max / T_P,
    "NVG_tick_hbar_over_W0_s": HBARC_MEV_M / C * 1.0 / 859.0 * 1.0,  # hbar/W0 = (hbar c/W0)/c
    "NVG_tick_excluded_if_lattice": (HBARC_MEV_M / 859.0 / C) > tau_max,
}

# 5. preferred-frame bounds the layering must respect
out["preferred_frame_bounds"] = {
    "alpha1_abs_max": 4e-5, "alpha2_abs_max": 1.6e-9,
    "gw170817_cT_minus_1": [-3e-15, 7e-16],
    "earth_velocity_wrt_CMB_km_s": 369.8,
}

path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1, default=str))
