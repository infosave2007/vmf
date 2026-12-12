#!/usr/bin/env python3
"""C1, C2, C4: Hubble-sphere entropy bound and its rate. Independent recomputation.

S = A/(4 l_P^2) with A = 4 pi (c/H)^2  ->  S/k_B = pi c^5 / (G hbar H^2).
No fitting: inputs fixed in declared.json (CODATA 2018, H0 = 67.4 and 70 km/s/Mpc).
"""
import json
import math
from pathlib import Path

import sympy as sp
from scipy import constants as sc
from scipy import integrate

c, G, hbar = sc.c, sc.G, sc.hbar
MPC = 3.0856775814913673e22
LN2 = math.log(2.0)
l_P = math.sqrt(hbar * G / c**3)
t_P = l_P / c
OMEGA_M = 0.315
S_REAL = 3.1e104  # k_B, quoted by the external text (Egan & Lineweaver 2010 total), taken as input

out = {"constants": {"c": c, "G": G, "hbar": hbar, "l_P_m": l_P, "t_P_s": t_P, "Mpc_m": MPC}}

# ---------- symbolic derivation of C2 ----------
t = sp.symbols("t", positive=True)
cs, Gs, hs, w = sp.symbols("c G hbar w", real=True)
H = sp.Function("H", positive=True)(t)
S = sp.pi * cs**5 / (Gs * hs * H**2)
dS = sp.diff(S, t)
# flat FLRW, single fluid p = w rho: Hdot = -(3/2)(1+w) H^2
dS_flat = sp.simplify(dS.subs(sp.Derivative(H, t), -sp.Rational(3, 2) * (1 + w) * H**2))
target = 3 * sp.pi * cs**5 * (1 + w) / (Gs * hs * H)
sym = {
    "S": str(S),
    "dS_dt_general": str(sp.simplify(dS)),
    "dS_dt_flat_fluid": str(dS_flat),
    "equals_3pi_c5_(1+w)_over_G_hbar_H": bool(sp.simplify(dS_flat - target) == 0),
    "limit_w_to_minus1": str(sp.limit(dS_flat, w, -1)),
}
# flat LCDM: 1 + w_eff = -2 Hdot/(3 H^2) = Omega_m(a)
a, Om = sp.symbols("a Omega_m", positive=True)
E2 = Om / a**3 + (1 - Om)
# Hdot/H^2 = (a/2) d ln E2 / da
one_plus_weff = sp.simplify(-sp.Rational(2, 3) * (a / 2) * sp.diff(sp.log(E2), a))
sym["flat_LCDM_1_plus_weff(a)"] = str(one_plus_weff)
sym["flat_LCDM_1_plus_weff_today"] = str(sp.simplify(one_plus_weff.subs(a, 1)))
# closed/open FLRW general: Hdot = -4 pi G (rho+p)/c^2-units + k c^2/a^2 ; the (1+w) form holds only for k = 0
sym["note_curvature"] = "with k != 0: Hdot = -(3/2)(1+w)(H^2 + k c^2/a^2) + k c^2/a^2, so the quoted rate formula is for k = 0 only"
out["symbolic"] = sym


# ---------- numbers ----------
def event_horizon_radius(H0, om=OMEGA_M):
    """Proper event-horizon radius today in flat LCDM: c * int_1^inf da / (a^2 H)."""
    f = lambda x: 1.0 / (x**2 * H0 * math.sqrt(om / x**3 + 1 - om))
    val, _ = integrate.quad(f, 1.0, math.inf, limit=400)
    return c * val


def block(H0_kms):
    H0 = H0_kms * 1e3 / MPC
    R_H = c / H0
    S_nat = math.pi * c**5 / (G * hbar * H0**2)        # in k_B
    S_alt = math.pi * R_H**2 / l_P**2                   # same thing via area
    rate_nat_per_s = 3 * math.pi * c**5 * OMEGA_M / (G * hbar * H0)
    rate_nat_per_tP = rate_nat_per_s * t_P
    R_E = event_horizon_radius(H0)
    S_E = math.pi * R_E**2 / l_P**2
    R_dS = c / (H0 * math.sqrt(1 - OMEGA_M))
    S_dS = math.pi * R_dS**2 / l_P**2
    return {
        "H0_km_s_Mpc": H0_kms,
        "H0_per_s": H0,
        "R_H_m": R_H,
        "R_H_over_l_P": R_H / l_P,
        "S_Hubble_kB": S_nat,
        "S_Hubble_kB_via_area": S_alt,
        "S_Hubble_bits": S_nat / LN2,
        "fraction_real_entropy_3.1e104": S_REAL / S_nat,
        "dS_dt_kB_per_s": rate_nat_per_s,
        "dS_dt_kB_per_Planck_time": rate_nat_per_tP,
        "dS_dt_bits_per_Planck_time": rate_nat_per_tP / LN2,
        "check_identity_3pi(1+w)R_H/l_P_nats": 3 * math.pi * OMEGA_M * R_H / l_P,
        "repo_channels_pi_RH_over_lP_over_ln2": math.pi * R_H / l_P / LN2,
        "ratio_external_rate_to_repo_channels": (rate_nat_per_tP / LN2) / (math.pi * R_H / l_P / LN2),
        "event_horizon_radius_m": R_E,
        "event_horizon_radius_Gly": R_E / 9.4607304725808e15 / 1e9,
        "S_event_horizon_now_kB": S_E,
        "S_de_Sitter_asymptotic_kB": S_dS,
        "ratio_S_Hubble_to_S_event_now": S_nat / S_E,
        "Hubble_rate_1plusw_matter_only(=1)_bits_per_tP": 3 * math.pi * 1.0 * R_H / l_P / LN2,
        "dS_dt_de_Sitter_w=-1": 0.0,
    }


out["H0_67.4"] = block(67.4)
out["H0_70"] = block(70.0)

q = {"S_max_kB": 2.27e122, "S_max_bits": 3.27e122, "fraction": 1.37e-18, "rate_bits_per_tP": 3.64e61, "R_H_over_l_P": 8.5e60}
b = out["H0_67.4"]
mine = {"S_max_kB": b["S_Hubble_kB"], "S_max_bits": b["S_Hubble_bits"], "fraction": b["fraction_real_entropy_3.1e104"],
        "rate_bits_per_tP": b["dS_dt_bits_per_Planck_time"], "R_H_over_l_P": b["R_H_over_l_P"]}
out["comparison_H0_67.4"] = {k: {"quoted": q[k], "mine": mine[k], "rel_diff": mine[k] / q[k] - 1} for k in q}

# Future of the Hubble-sphere entropy rate in flat LCDM: 1+w_eff(a) = Om a^-3/(Om a^-3 + 1-Om)
fut = []
H0 = 67.4e3 / MPC
for aa in (1.0, 2.0, 5.0, 10.0, 100.0):
    e2 = OMEGA_M / aa**3 + 1 - OMEGA_M
    opw = (OMEGA_M / aa**3) / e2
    Hh = H0 * math.sqrt(e2)
    fut.append({"a": aa, "1+w_eff": opw, "rate_bits_per_tP": 3 * math.pi * opw * c / Hh / l_P / LN2})
out["LCDM_future_rate"] = fut

Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
