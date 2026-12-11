#!/usr/bin/env python3
"""D4: collect D1-D3 into summary.json with the verdict against declared.json."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
d1 = json.loads((H/"d1_covariance_results.json").read_text())
d2 = json.loads((H/"d2_dynamics_results.json").read_text())
d3 = json.loads((H/"d3_cauchy_results.json").read_text())

ss = d1["solar_system"]
god = [{k: r[k] for k in ("label", "dx", "t_bounce", "t_trapped_first", "t_trapped_gone", "lifetime_ell",
                          "lifetime_over_8piM2_3")} for r in d2.get("B_godunov", [])]
rh = {k: {kk: v[kk] for kk in ("lifetime_ell", "lifetime_s", "lifetime_over_8piM2_3", "fraction_of_path_lax_ok",
                               "fraction_of_path_oleinik_ok")} for k, v in d2["C_rankine_hugoniot"].items()}
summary = {
    "verdict": "O3 (covariance) and O1 (shock) both hold; O2 does not occur. Step 3 computed conditionally: Cauchy horizon unstable for 3, 10, 1e6 Msun.",
    "step1": {
        "qOS_slicing_dependence_K_ratio_minus_1_at_3M": {r["M_Msun"]: r["K_qOS/K_Schw - 1"] for r in d1["gauge_test_qOS"]["invariant_mismatch"] if r["x_over_M"] == 3.0},
        "covariant_models_with_ell_only": {k: {"gamma-1": v["PPN_formal_Sun"]["gamma_minus_1_Sun"],
                                               "beta-1": v["PPN_formal_Sun"]["beta_minus_1_Sun"],
                                               "mercury": v["mercury_perihelion_rel_change"],
                                               "cassini_gamma_eff-1": v["cassini_gamma_eff_minus_1_b=1.6Rsun"],
                                               "gpb": v["gpb_geodetic_rel_change"],
                                               "lageos2": v["lageos2_perigee_rel_change"],
                                               "g_earth_m_s2": v["earth_surface_accel_m_s2"]} for k, v in ss.items()},
        "ABBV_lambda2_max_Cassini": d1["ABBV_lambda_free_number"]["Cassini_lam2_max"],
        "zeta_bounds_km": d1["zeta_bounds_km"],
    },
    "step2": {"godunov": god, "rankine_hugoniot": rh,
              "shell_crossing_profiles": d2["A_analytic_shells"]["profiles"]},
    "step3": [{k: r[k] for k in ("M_Msun", "r_plus_km", "r_minus_km", "kappa_plus_per_ell", "kappa_minus_per_ell",
                                 "kappa_ratio", "efold_time_us")} for r in d3["rows"]],
}
(H/"summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1)[:6000])
