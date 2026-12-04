#!/usr/bin/env python3
"""C4: Kerr-Hayward horizon threshold M_crit(a) applied to binary-neutron-star prompt-collapse remnants, and the
sensitivity of ell_NVG (hence M_crit, M_Davies, M_baby) to the form of the dilaton potential at W = 0.

Uses kerr_hayward_delta of verification/nvg_frontier7_echo_comb_1p1d.py unchanged (Bambi-Modesto Kerr-Hayward,
m(r) = M r^3/(r^3 + 2 M ell^2)) and the ell_NVG of the frozen Bridge8 quartic (rho_c = lam_W W0^4 / 4).
Validation: reproduce the stored Frontier-7 table M_crit(a) at a = 0, 0.3, 0.5, 0.7, 0.9, 0.99.
Remnant (M, chi) values are literature ranges quoted from memory (flagged).  Zero new parameters.
"""
import json
import math
from pathlib import Path

from scipy.optimize import brentq, minimize_scalar

import nvg_frontier7_echo_comb_1p1d as f7

OUT = Path(__file__).resolve().parent / "c4_results.json"
ell = f7._ell_nvg_bag_km()
MSUN = f7.M_SUN_KM


def lt_ext(a):
    if a == 0.0:
        return f7.EXTREMAL_L_TILDE
    g = lambda lt: minimize_scalar(lambda r: f7.kerr_hayward_delta(r, a, lt), bounds=(0.3, 2.5), method="bounded").fun
    return brentq(g, 1e-4, 0.90, xtol=1e-12)


def mcrit(a, ell_km=ell):
    return ell_km / lt_ext(a) / MSUN


stored = json.loads(Path("verification/nvg_frontier7_echo_comb_1p1d_results.json").read_text())["kerr_hayward_spin_thresholds"]
val = [{"a": r["a_over_M"], "stored": r["M_crit_Msun_at_ell_NVG"], "recomputed": mcrit(r["a_over_M"]),
        "rel": mcrit(r["a_over_M"]) / r["M_crit_Msun_at_ell_NVG"] - 1} for r in stored]
grid = {f"{a:.2f}": mcrit(a) for a in (0.0, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)}


def a_crit_for_mass(M):
    """smallest spin at which a remnant of mass M is horizonless (M < M_crit(a))."""
    if M < mcrit(0.0):
        return 0.0
    return brentq(lambda a: mcrit(a) - M, 1e-6, 0.995, xtol=1e-8)


remnants = {
    "GW190425_prompt_collapse": {"M_range": [3.1, 3.3], "chi_range": [0.70, 0.85],
                                  "note": "M_tot 3.4 Msun (LVK 2020); prompt-collapse BH keeps ~0.1-0.2 Msun less and chi ~0.7-0.85 "
                                          "(numerical-relativity range, quoted from memory)"},
    "GW170817_delayed_collapse": {"M_range": [2.4, 2.65], "chi_range": [0.60, 0.80],
                                   "note": "M_tot 2.74 Msun; if/when the HMNS collapsed: M ~2.4-2.65, chi ~0.6-0.8 (from memory)"},
    "GW230529_remnant": {"M_range": [4.5, 5.5], "chi_range": [0.45, 0.65],
                         "note": "NSBH-like, primary 2.5-4.5 Msun; remnant mass/spin ranges from memory"},
}
for k, r in remnants.items():
    r["a_needed_for_horizonless_at_Mlo"] = a_crit_for_mass(r["M_range"][0])
    r["a_needed_for_horizonless_at_Mhi"] = a_crit_for_mass(r["M_range"][1])
    r["M_crit_at_chi_lo"] = mcrit(r["chi_range"][0])
    r["M_crit_at_chi_hi"] = mcrit(r["chi_range"][1])
    corners = [(M, c, M < mcrit(c)) for M in r["M_range"] for c in r["chi_range"]]
    r["horizonless_corners"] = corners
    r["verdict"] = ("horizonless over the whole range" if all(c[2] for c in corners) else
                    ("horizon over the whole range" if not any(c[2] for c in corners) else "depends on (M, chi) within the range"))

# vacuum-energy sensitivity: ell ~ rho_c^(-1/2); author's own potential variants (Paper 2) leave nuclear/stellar matter unchanged
lamW, W0 = f7.f4.LAM_W, f7.f4.W0_MEV
rho_q = lamW * W0 ** 4 / 4
variants = {
    "quartic_U_W(0)=lam W0^4/4 (Frontiers 7,15,16,22)": rho_q,
    "Migdal-Shifman with NVG curvature, E_vac = lam W0^4/8 (Paper 2, E_vac^1/4 = 517.0 MeV)": lamW * W0 ** 4 / 8,
    "Migdal-Shifman with SVZ normalisation E_vac^1/4 = 250 MeV (Paper 2)": 250.0 ** 4,
}
sens = {}
for k, rho in variants.items():
    e = ell * math.sqrt(rho_q / rho)
    sens[k] = {"rho_c_MeV4": rho, "rho_c_quarter_MeV": rho ** 0.25, "ell_km": e, "M_crit_a0_Msun": mcrit(0.0, e),
               "M_crit_a0.7_Msun": mcrit(0.7, e), "M_Davies_Msun": 27.0 / 16.0 * e / MSUN,
               "M_baby_Msun (0.5 x 2 ell/r_s scaling, ~ ell)": 0.7455 * e / ell}
res = {"ell_NVG_km": ell, "validation_vs_frontier7": val, "max_abs_rel_validation": max(abs(v["rel"]) for v in val),
       "M_crit_of_a": grid, "remnants": remnants, "vacuum_form_sensitivity": sens,
       "MS_over_quartic_check": "U_MS''(W0) = 16 E_vac / W0^2 = U_quartic''(W0) = 2 lam W0^2  =>  E_vac = lam W0^4 / 8 (exact)"}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
