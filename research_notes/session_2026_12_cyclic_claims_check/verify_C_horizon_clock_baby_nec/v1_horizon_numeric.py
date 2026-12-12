"""Independent recheck of C1, C2, C4 (horizon entropy, its rate, de Sitter limit).

Route (different from a closed-formula evaluation):
  * S is computed as area/(4 l_P^2) for a sphere of radius R = c/H (geometric definition).
  * dS/dt is obtained by a numerical finite difference of S along a numerically integrated
    flat LCDM history a(t) (solve_ivp), not from the formula 3 pi c^5 (1+w)/(G hbar H).
  * event horizon and particle horizon by direct quadrature of c da/(a^2 H).
  * the closed formula is then compared with the finite-difference value.
Constants: CODATA 2018 typed by hand (no scipy.constants), Mpc from IAU parsec.
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad

c = 299792458.0
G = 6.67430e-11
hbar = 1.054571817e-34
AU = 149597870700.0
PC = AU * 648000.0 / math.pi
MPC = 1e6 * PC
LN2 = math.log(2.0)
lP = math.sqrt(hbar * G / c**3)
tP = lP / c
GYR = 1e9 * 365.25 * 86400.0
GLY = c * GYR

def run(H0_kms, Om=0.315, with_radiation=False):
    H0 = H0_kms * 1e3 / MPC
    h = H0_kms / 100.0
    Orad = 4.18e-5 / h**2 * (1.0 if with_radiation else 0.0)   # photons + massless neutrinos
    OL = 1.0 - Om - Orad
    H = lambda a: H0 * math.sqrt(Om / a**3 + Orad / a**4 + OL)
    S_of_a = lambda a: 4.0 * math.pi * (c / H(a))**2 / (4.0 * lP**2)      # k_B
    # history: integrate t(a) forward/backward around a = 1 with an ODE for a(t)
    rhs = lambda t, y: [y[0] * H(y[0])]
    dt = 1.0e-4 / H0                           # small step around today
    sol = solve_ivp(rhs, [0.0, dt], [1.0], rtol=1e-13, atol=1e-15)
    a_plus = sol.y[0, -1]
    sol = solve_ivp(rhs, [0.0, -dt], [1.0], rtol=1e-13, atol=1e-15)
    a_minus = sol.y[0, -1]
    dSdt_fd = (S_of_a(a_plus) - S_of_a(a_minus)) / (2.0 * dt)             # k_B per second
    # effective w today measured from the numerical history: Hdot = -(3/2)(1+w)H^2
    Hdot_fd = (H(a_plus) - H(a_minus)) / (2.0 * dt)
    one_plus_w = -2.0 * Hdot_fd / (3.0 * H0**2)
    dSdt_formula = 3.0 * math.pi * c**5 * one_plus_w / (G * hbar * H0)
    S0 = S_of_a(1.0)
    # far future: rate at a = 2, 10, 1000 by finite difference in a
    fut = {}
    for a in (2.0, 10.0, 1000.0):
        da = 1e-6 * a
        dSda = (S_of_a(a + da) - S_of_a(a - da)) / (2 * da)
        fut[str(a)] = dSda * a * H(a) * tP / LN2
    S_inf = 4.0 * math.pi * (c / (H0 * math.sqrt(OL)))**2 / (4.0 * lP**2)
    # event horizon today (physical = comoving at a = 1) and particle horizon
    d_eh = quad(lambda a: c / (a * a * H(a)), 1.0, np.inf, epsabs=0, epsrel=1e-12)[0]
    lo = 1e-12 if not with_radiation else 0.0
    d_ph = quad(lambda x: c * 2 * x / ((x * x) ** 2 * H(x * x)) if x > 0 else 0.0, math.sqrt(max(lo, 1e-300)), 1.0,
                epsabs=0, epsrel=1e-12)[0]   # substitution a = x^2 removes the a^-1/2 endpoint singularity
    S_eh = math.pi * d_eh**2 / lP**2
    R_H = c / H0
    vol_frac_hubble = (R_H / d_ph)**3
    vol_frac_eh = (d_eh / d_ph)**3
    S_real = 3.1e104
    return {
        "H0_km_s_Mpc": H0_kms, "Omega_m": Om, "with_radiation": with_radiation,
        "R_H_m": R_H, "R_H_over_lP": R_H / lP,
        "S_hubble_kB": S0, "S_hubble_bits": S0 / LN2,
        "S_formula_pi_c5_over_G_hbar_H2_kB": math.pi * c**5 / (G * hbar * H0**2),
        "fraction_3p1e104_over_S_hubble": S_real / S0,
        "one_plus_w_eff_from_numeric_history": one_plus_w,
        "dSdt_finite_difference_kB_per_s": dSdt_fd,
        "dSdt_finite_difference_kB_per_tP": dSdt_fd * tP,
        "dSdt_finite_difference_bits_per_tP": dSdt_fd * tP / LN2,
        "dSdt_closed_formula_bits_per_tP": dSdt_formula * tP / LN2,
        "rel_diff_fd_vs_formula": dSdt_fd / dSdt_formula - 1.0,
        "identity_3pi_1pw_RH_over_lP_over_ln2": 3 * math.pi * one_plus_w * (R_H / lP) / LN2,
        "future_rate_bits_per_tP_at_a": fut,
        "S_hubble_asymptotic_kB": S_inf,
        "event_horizon_now_Gly": d_eh / GLY, "S_event_horizon_now_kB": S_eh,
        "particle_horizon_Gly": d_ph / GLY,
        "volume_fraction_hubble_sphere_of_observable": vol_frac_hubble,
        "volume_fraction_event_horizon_of_observable": vol_frac_eh,
        "like_for_like_fraction_hubble (3.1e104 * vol_frac / S_hubble)": S_real * vol_frac_hubble / S0,
        "like_for_like_fraction_event_horizon (3.1e104 * vol_frac_eh / S_eh)": S_real * vol_frac_eh / S_eh,
        "Egan_Lineweaver_own_ratio_1.2e103_over_2.6e122": 1.2e103 / 2.6e122,
        "repo_channels_pi_RH_over_lP_over_ln2": math.pi * (R_H / lP) / LN2,
        "ratio_external_rate_to_repo_channels": (dSdt_fd * tP / LN2) / (math.pi * (R_H / lP) / LN2),
    }

out = {"constants": {"c": c, "G": G, "hbar": hbar, "Mpc_m": MPC, "l_P_m": lP, "t_P_s": tP},
       "H0_67.4": run(67.4), "H0_70": run(70.0), "H0_67.4_with_radiation": run(67.4, with_radiation=True)}

# sympy derivation, independent path: differentiate S(H(t)) with Hdot from the two Friedmann equations incl. curvature
import sympy as sp
t = sp.symbols("t")
Gs, hb, cs, w, k = sp.symbols("G hbar c w k", real=True)
a = sp.Function("a")(t)
Hs = sp.diff(a, t) / a
rho = sp.Function("rho")(t)
# Friedmann: H^2 = 8 pi G rho/3 - k c^2/a^2 ; continuity: rho' = -3 H (1+w) rho
H2 = sp.Rational(8, 3) * sp.pi * Gs * rho - k * cs**2 / a**2
dH2 = sp.diff(H2, t).subs(sp.diff(rho, t), -3 * Hs * (1 + w) * rho)
Hsym = sp.symbols("H", positive=True); asym = sp.symbols("a", positive=True)
# 2 H Hdot = dH2 -> Hdot
Hdot = sp.simplify((dH2 / (2 * Hs)).subs(rho, (Hsym**2 + k * cs**2 / asym**2) * 3 / (8 * sp.pi * Gs)).subs(a, asym))
S = sp.pi * cs**5 / (Gs * hb * Hsym**2)
dS = sp.simplify(sp.diff(S, Hsym) * Hdot)
out["symbolic"] = {
    "Hdot_general_k": str(Hdot),
    "Hdot_k0": str(sp.simplify(Hdot.subs(k, 0))),
    "dSdt_k0": str(sp.simplify(dS.subs(k, 0))),
    "dSdt_k0_minus_claim": str(sp.simplify(dS.subs(k, 0) - 3 * sp.pi * cs**5 * (1 + w) / (Gs * hb * Hsym))),
    "dSdt_general_k": str(dS),
    "limit_w_to_minus1_k0": str(sp.limit(dS.subs(k, 0), w, -1)),
    "note": "for k != 0 the Hubble sphere is not the apparent horizon (R_A = c/sqrt(H^2 + k c^2/a^2)) and the rate gets an extra term",
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
