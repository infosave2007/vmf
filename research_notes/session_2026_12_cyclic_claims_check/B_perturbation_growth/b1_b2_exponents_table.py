#!/usr/bin/env python3
"""B1/B2: GR exponents for a contracting FLRW with p = w rho, and the table at H_b/H_0.

(a) shear: sigma^2 ~ a^-6, rho ~ a^(-3(1+w)), H^2 ~ rho (flat FLRW, GR)  ->  Omega_sigma as a power of |H|.
(b) superhorizon comoving curvature perturbation zeta (= R on comoving slices), constant w:
    (z^2 zeta')' + c_s^2 k^2 z^2 zeta = 0 (conformal time), z^2 ~ a^2 eps, eps = 3(1+w)/2 constant.
    k -> 0:  zeta = C1 + C2 * Int dt / (a^3 eps).  The second (non-constant) mode is expressed as a power of |H|.
(c) the table of the external text, recomputed for l = 2.2017 km and 2.2 km, H_0 = 67.4 and 70 km/s/Mpc.
No fitting.  Inputs were fixed in declared.json.
"""
import json
from pathlib import Path
import sympy as sp
import mpmath as mp

out = {}
w, a, t, p = sp.symbols("w a t p", positive=True)
# ---------------- (a) shear fraction
Hpow_of_a = -sp.Rational(3, 2) * (1 + w)                  # H ~ a^(-3(1+w)/2)
Omega_sigma_pow_of_a = -6 + 3 * (1 + w)                   # sigma^2/rho
expo_sigma = sp.simplify(Omega_sigma_pow_of_a / Hpow_of_a)
out["Omega_sigma_exponent_in_|H|"] = str(sp.factor(expo_sigma))
out["Omega_sigma_exponent_minus_claim"] = str(sp.simplify(expo_sigma - 2 * (1 - w) / (1 + w)))
# ---------------- (b) second mode of zeta
# contraction: a = (-t)^p, t < 0, p = 2/(3(1+w)); tau = -t > 0.  H = -p/tau.
tau = sp.Symbol("tau", positive=True)
pp = 2 / (3 * (1 + w))
aa = tau ** p
integrand = 1 / aa ** 3                                    # eps constant
mode2 = sp.integrate(integrand, tau)                       # ~ tau^(1-3p)/(1-3p)   (p != 1/3, i.e. w != 1)
pow_tau = sp.simplify(sp.diff(sp.log(mode2), tau) * tau)   # d ln mode2 / d ln tau
pow_H = sp.simplify((-pow_tau).subs(p, pp))                # |H| ~ 1/tau
out["zeta_second_mode_exponent_in_|H|"] = str(sp.factor(pow_H))
out["zeta_second_mode_exponent_minus_claim"] = str(sp.simplify(pow_H - (1 - w) / (1 + w)))
out["zeta_second_mode_w_equal_1"] = "Int dtau/tau = ln(tau): logarithmic, no power law (p = 1/3)"
# check that it solves the k = 0 equation d/dt (a^3 eps dzeta/dt) = 0
zeta2 = tau ** (1 - 3 * p)
out["check_k0_equation_residual"] = str(sp.simplify(sp.diff(aa ** 3 * sp.diff(zeta2, tau), tau)))
# power of the scale factor: zeta2 ~ a^((1-3p)/p)
pow_a = sp.simplify(((1 - 3 * p) / p).subs(p, pp))
out["zeta_second_mode_exponent_in_a"] = str(sp.factor(pow_a))          # -3(1-w)/2
out["note_variable"] = ("The exponent (1-w)/(1+w) belongs to the NON-CONSTANT superhorizon solution of the comoving curvature "
                        "perturbation zeta (uniform-field / comoving slicing). The other solution is constant for every w. "
                        "For w < 1 the non-constant one grows towards the crunch, for w > 1 it decays. "
                        "In Newtonian gauge the potential Phi has modes const and H/a: there H/a grows in contraction for every w > -1.")
# Newtonian-gauge decaying mode H/a as power of |H| for comparison
out["Phi_mode_H_over_a_exponent_in_|H|"] = str(sp.simplify(1 + sp.Rational(2, 3) / (1 + w)))
# ---------------- (c) table
mp.mp.dps = 30
c_km_s = mp.mpf("299792.458")
Mpc_km = mp.mpf("3.0856775814913673e19")
table = {}
for l_km in ("2.2017", "2.2"):
    for H0 in ("67.4", "70.0"):
        Hb = c_km_s / mp.mpf(l_km)                       # 1/s
        H0s = mp.mpf(H0) / Mpc_km
        L = mp.log10(Hb / H0s)
        rows = []
        for wn, wv in (("0", mp.mpf(0)), ("1/3", mp.mpf(1) / 3), ("1", mp.mpf(1)), ("10", mp.mpf(10)), ("50", mp.mpf(50))):
            eR = (1 - wv) / (1 + wv)
            rows.append({"w": wn, "log10_R_factor": float(eR * L), "log10_Omega_sigma_factor": float(2 * eR * L),
                         "N_a_efolds_of_contraction": float(2 / (3 * (1 + wv)) * L * mp.log(10))})
        table[f"l={l_km}km,H0={H0}"] = {"H_b_per_s": float(Hb), "H_0_per_s": float(H0s), "log10(H_b/H_0)": float(L), "rows": rows}
out["table"] = table
claimed = {"0": (22.8, 45.6, 35.0), "1/3": (11.4, 22.8, 26.2), "1": (0.0, 0.0, 17.5), "10": (-18.7, -37.3, 3.18), "50": (-21.9, -43.8, 0.69)}
ref = table["l=2.2km,H0=67.4"]
cmp_ = []
for r in ref["rows"]:
    cR, cS, cN = claimed[r["w"]]
    cmp_.append({"w": r["w"], "R: mine/claimed": [round(r["log10_R_factor"], 2), cR], "Omega_sigma: mine/claimed": [round(r["log10_Omega_sigma_factor"], 2), cS],
                 "N_a: mine/claimed": [round(r["N_a_efolds_of_contraction"], 3), cN],
                 "ok": bool(abs(r["log10_R_factor"] - cR) <= 0.1 and abs(r["log10_Omega_sigma_factor"] - cS) <= 0.1 and abs(r["N_a_efolds_of_contraction"] - cN) <= (0.02 if cN < 5 else 0.1))})
out["comparison_with_claimed_table (l=2.2km, H0=67.4)"] = cmp_
out["all_cells_ok"] = all(c["ok"] for c in cmp_)
out["claimed_log10_ratio_22.79_vs_mine"] = {k: round(v["log10(H_b/H_0)"], 4) for k, v in table.items()}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
