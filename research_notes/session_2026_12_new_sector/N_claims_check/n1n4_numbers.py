#!/usr/bin/env python3
"""N1/N4 small recomputations (own code): Hayward horizons and surface gravities versus Kerr,
M_crit, u at Earth, Solar-System margins from the corrections listed in the G report,
closed-universe bounce radius. No fitting; ell = 2.2017 km."""
import json, math
from pathlib import Path
from scipy.optimize import brentq
OUT = Path(__file__).resolve().parent / "n1n4_numbers.json"
ELL, GM, C_KM_S = 2.2016728785467903, 1.476625038, 299792.458
out = {}

# --- N4: M_crit and its dependence on the tower (values of the alternatives are from L and G reports)
out["M_crit_Hayward_Msun"] = 3*math.sqrt(3)/4*ELL/GM
out["M_crit_alternatives_from_repo_reports"] = {"Hayward_without_psi2_action_A (L report)": 1.4910, "example_of_2509.19016 (L report)": 1.2017,
                                                "Catalan_tower_qOS (G report)": 2.2956, "old_repo_convention_rho_c=W0^4 (nvg_mcrit_gwtc_check.py)": 0.99}
out["check_GM_over_c2_equals_ell"] = ELL/GM   # 1.4910

# --- N1: static Hayward f = 1 - 2 M r^2/(r^3 + 2 M ell^2); horizons and kappa
def hay(Msun):
    M = GM*Msun
    f = lambda r: 1 - 2*M*r*r/(r**3 + 2*M*ELL**2)
    df = lambda r: (f(r*(1+1e-7)) - f(r*(1-1e-7)))/(2e-7*r)
    rmin = brentq(lambda r: df(r), 0.5*ELL, 3*M)  # minimum of f between the horizons
    rm = brentq(f, 1e-6, rmin); rp = brentq(f, rmin, 4*M)
    kp, km = 0.5*df(rp), -0.5*df(rm)
    return {"M_sun": Msun, "r_plus_km": rp, "r_minus_km": rm, "kappa_minus_over_kappa_plus": km/kp,
            "efold_time_1_over_kappa_minus_microsec": 1/km/C_KM_S*1e6, "u_at_r_plus": 2*M*ELL**2/rp**3}
out["hayward_inner_horizon"] = [hay(M) for M in (3, 10, 62, 1e6)]
def kerr(Msun, a):
    M = GM*Msun; s = math.sqrt(1 - a*a); rp, rm = M*(1+s), M*(1-s)
    km = (rp - rm)/(4*M*rm)
    return {"M_sun": Msun, "a": a, "kappa_minus_over_kappa_plus": rp/rm, "efold_time_1_over_kappa_minus_microsec": 1/km/C_KM_S*1e6}
out["kerr_GR_inner_horizon"] = [kerr(M, a) for M in (3, 10, 62) for a in (0.3, 0.7, 0.9)]

# --- N4: Solar System. u = 2 G M ell^2/(c^2 r^3)
GM_EARTH_KM, R_EARTH = 4.4350280e-6, 6371.0
GM_SUN_KM = GM
u_earth = 2*GM_EARTH_KM*ELL**2/R_EARTH**3
out["u_Earth_surface"] = u_earth
out["g_shift_Earth_leading_minus_4u"] = -4*u_earth
def peri(p_km, e): return -(4 + e*e)*ELL**2/p_km**2      # derived here: delta(varpi)/delta_GR for delta f = 4 M^2 ell^2/r^4
out["perihelion_rel_shift"] = {"Mercury": peri(5.7909e7*(1 - 0.2056**2), 0.2056), "LAGEOS-II": peri(12163.0*(1 - 0.0135**2), 0.0135)}
corr = {  # |correction| (recomputed above where possible, else read from G/g3_tests.json), threshold used in G report
    "Earth surface g": (abs(4*u_earth), 1e-9),
    "GP-B geodetic (from g3_tests.json)": (2.493161325558705e-16, 2.8e-3),
    "LAGEOS-II perigee, fraction of GR effect": (abs(out["perihelion_rel_shift"]["LAGEOS-II"]), 2e-2),
    "Mercury perihelion, fraction of GR effect": (abs(out["perihelion_rel_shift"]["Mercury"]), 1e-4),
    "Cassini gamma-1 (from g3_tests.json)": (2.44813634531033e-18, 2.3e-5),
}
out["solar_system_margins"] = {k: {"correction": c, "threshold": t, "margin": t/c, "log10_margin": math.log10(t/c)} for k, (c, t) in corr.items()}
lm = [v["log10_margin"] for v in out["solar_system_margins"].values()]
out["margin_range_log10"] = [min(lm), max(lm)]

# --- N4: closed-universe bounce radius on the Hayward tower: H = 0 -> a_b = ell sqrt((1+x_b)/x_b)
out["bounce_radius_km"] = {f"x_b=1e{n}": ELL*math.sqrt((1 + 10.0**n)/10.0**n) for n in (1, 2, 3, 4, 8, 12, 45)}
out["bounce_density_over_rho_c_for_our_universe (H, K reports)"] = "1e45..1e48 (not rho_c)"
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
