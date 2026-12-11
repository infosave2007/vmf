#!/usr/bin/env python3
"""B3: exterior of the mu-bar (LQC) sector with gamma^2 Delta = ell^2.

(a) quantum Oppenheimer-Snyder / Kelly-Santacruz-Wilson-Ewing vacuum:
    LQC dust ball  Rdot^2 = (2M/R)(1 - rho/rho_c)  matched to a static exterior gives
    f(r) = 1 - 2M/r + 4 ell^2 M^2 / r^4    (alpha = 4 gamma^2 Delta = 4 ell^2; no new number).
    Horizons, minimal BH mass, bounce radius, Kretschmann, PPN, perihelion, photon sphere,
    shadow, eikonal QNM, effective stress tensor.
(b) AOS exterior with the exact area-gap db (from b2): asymptotic drift A ~ R^eps,
    eps = sqrt(1+db^2)-1, extra acceleration eps c^2/r.
(c) mu_0: eps = sqrt(1+d^2)-1 for dimensionless d (a new number).
Units: ell = 1, G = c = 1.
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
OUT = HERE / "b3_exterior_qos_results.json"
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
MSUN = GM_SUN_KM / ELL_KM  # solar mass in ell units
AU_ELL = 1.495978707e8 / ELL_KM
CASSINI = 2.3e-5


def f(r, M):
    return 1 - 2 * M / r + 4 * M * M / r**4


def fp(r, M):
    return 2 * M / r**2 - 16 * M * M / r**5


def fpp(r, M):
    return -4 * M / r**3 + 80 * M * M / r**6


def kretschmann(r, M):
    return fpp(r, M) ** 2 + 4 * fp(r, M) ** 2 / r**2 + 4 * (1 - f(r, M)) ** 2 / r**4


# ---- (a1) consistency: dust-ball matching reproduces f ----
def match_check(M):
    errs = []
    for R in np.linspace((2 * M) ** (1 / 3) * 1.0001, 10 * M, 50):
        rho = 3 * M / (4 * math.pi * R**3); rho_c = 3 / (8 * math.pi)
        Rdot2 = (2 * M / R) * (1 - rho / rho_c)
        errs.append(abs((1 - Rdot2) - f(R, M)))
    return max(errs)


M_min = (4 / 3) ** 1.5
rows = []
for M_sun in (0.5, 1.0, 2.0, 2.3, 2.5, 3.0, 5.0, 10.0, 30.0, 62.0, 100.0, 4.3e6, 6.5e9):
    M = M_sun * MSUN
    Rb = (2 * M) ** (1 / 3)
    r_fmin = 2 * M ** (1 / 3)
    fmin = f(r_fmin, M)
    horizons = []
    if fmin < 0:
        horizons = [brentq(f, Rb, r_fmin, args=(M,), xtol=1e-14 * Rb, rtol=1e-15),
                    brentq(f, r_fmin, 10 * M + 10, args=(M,))]
    # Kretschmann max over the region r >= R_b (exterior of the dust ball at bounce)
    rr = np.geomspace(Rb, max(50 * M, 50 * Rb), 200001)
    Kx = kretschmann(rr, M)
    # photon sphere: extremum of f/r^2
    if M > 0.3:
        res = minimize_scalar(lambda r: -f(r, M) / r**2, bounds=(max(Rb, horizons[1] if horizons else Rb) * 1.0001, 10 * M + 10), method="bounded",
                              options={"xatol": 1e-12 * M})
        rc = res.x; fc = f(rc, M)
        bc = rc / math.sqrt(fc)
        Om = math.sqrt(fc) / rc
        lam = math.sqrt(max(fc * (2 * fc - rc * rc * fpp(rc, M)), 0) / (2 * rc * rc))
        ph = {"r_ph_over_M": rc / M, "shadow_b_over_M": bc / M, "shadow_rel_shift": bc / (3 * math.sqrt(3) * M) - 1,
              "eikonal_Re_omega_rel_shift": Om * 3 * math.sqrt(3) * M - 1,
              "eikonal_Im_omega_rel_shift": lam * 3 * math.sqrt(3) * M - 1}
    else:
        ph = None
    rows.append({
        "M_Msun": M_sun, "M_ell": M, "R_bounce_ell": Rb, "f_at_R_bounce": f(Rb, M),
        "f_min": fmin, "has_horizon": bool(fmin < 0), "horizons_r_minus_r_plus_ell": horizons,
        "R_bounce_inside_r_minus": bool(horizons and Rb < horizons[0]),
        "r_plus_over_2M_minus_1": (horizons[1] / (2 * M) - 1) if horizons else None,
        "K_ext_at_R_bounce_ell_m4": float(kretschmann(Rb, M)), "K_ext_max_ell_m4": float(Kx.max()),
        "matching_residual": match_check(M), "photon_sphere": ph,
    })

# ---- PPN / solar system ----
q_sun = 4 * MSUN**2
frac_AU = (q_sun / AU_ELL**4) / (2 * MSUN / AU_ELL)
r_merc = 5.7909e7 / ELL_KM
frac_merc = (q_sun / r_merc**4) / (2 * MSUN / r_merc)
r_sunsurf = 6.957e5 / ELL_KM
frac_sunsurf = (q_sun / r_sunsurf**4) / (2 * MSUN / r_sunsurf)
M_earth = 4.435e-6 / ELL_KM
r_moon = 3.844e5 / ELL_KM
frac_moon = (4 * M_earth**2 / r_moon**4) / (2 * M_earth / r_moon)
# perihelion: extra precession per orbit for delta Phi = q/(2 r^4) (n=4 power law), circular approx
# delta omega/orbit ~ pi * n(n-1) * deltaPhi/(M/r) ~ 12 pi * frac  (order-of-magnitude, exact coefficient irrelevant)
ppn = {
    "gamma_PPN_minus_1": 0.0, "beta_PPN_minus_1": 0.0,
    "reason": "g_tt g_rr = -1 exactly and correction is O(M^2 ell^2 / r^4): beyond 1PN (gamma) and 2PN-order (beta) terms",
    "rel_correction_to_2M_over_r_at_1AU": frac_AU,
    "rel_correction_at_Sun_surface": frac_sunsurf,
    "rel_correction_at_Mercury": frac_merc,
    "Mercury_extra_precession_rad_per_orbit_order": 12 * math.pi * frac_merc * (MSUN / r_merc),
    "GR_Mercury_precession_rad_per_orbit": 6 * math.pi * MSUN / (r_merc * (1 - 0.2056**2)),
    "LLR_rel_correction_Earth_at_Moon": frac_moon,
    "cassini_margin": CASSINI / frac_sunsurf,
}

# ---- effective stress tensor of the exterior ----
eff = {
    "m(r)": "M - 2 ell^2 M^2 / r^3",
    "rho_eff": "3 ell^2 M^2/(2 pi r^6) = ell^2 K_Schw/(32 pi)",
    "p_r": "-rho_eff", "p_t": "+2 rho_eff",
    "NEC": "rho+p_r = 0, rho+p_t = 3 rho >= 0 (satisfied)",
}

# ---- (b) AOS exterior with exact area-gap db from b2 ----
b2 = json.loads((HERE / "b2_interior_aos_results.json").read_text())
aos = []
for r in b2["aos_exact_rows"]:
    if r.get("conditions_solved"):
        eps = r["eps_exterior_sqrt1pdb2_m1"]
        aos.append({"M_Msun": r["M_Msun"], "db": r["db_exact"], "eps": eps,
                    "eps_over_cassini": eps / CASSINI,
                    "extra_accel_over_newton_at_r_100M": eps * 100.0,
                    })
solved = sorted([r for r in b2["aos_exact_rows"] if r.get("conditions_solved")], key=lambda r: r["M_ell"])
eps_small = float(np.interp(math.log(MSUN), [math.log(r["M_ell"]) for r in solved], [r["eps_exterior_sqrt1pdb2_m1"] for r in solved]))
aos_sun = {
    "eps_Sun_interpolated_M=0.67ell": eps_small,
    "Cassini_violation_factor_at_least": eps_small / CASSINI,
    "extra_accel_eps_c2_over_r_at_1AU_m_s2": eps_small * (2.99792458e8) ** 2 / 1.495978707e11,
    "Newtonian_solar_accel_at_1AU_m_s2": 5.93e-3,
}

# ---- (c) mu_0 ----
d_cas = math.sqrt((1 + CASSINI) ** 2 - 1)
mu0 = {"eps(d)": "sqrt(1+d^2)-1 (mass-independent)", "d_max_cassini": d_cas,
       "d_natural_1_eps": math.sqrt(2) - 1,
       "verdict": "dimensionless d cannot be built from ell; d is a new number, and Cassini needs d < 6.8e-3"}

res = {"M_min_horizon_ell": M_min, "M_min_horizon_km": M_min * ELL_KM, "M_min_horizon_Msun": M_min / MSUN,
       "K_interior_dust_bounce_ell_m4": 27.0,
       "qos_rows": rows, "ppn": ppn, "effective_fluid": eff, "aos_exterior": aos, "aos_small_mass": aos_sun,
       "mu0": mu0}
OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=1))
