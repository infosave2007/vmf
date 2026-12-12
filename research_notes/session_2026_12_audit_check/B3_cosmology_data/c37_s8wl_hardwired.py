#!/usr/bin/env python3
"""Claim 3.7 (first half): S8_WL = 0.785 in f80 is fixed by algebra, not predicted.

f80 lines 410-412:  wl_fac = r/(1+r), r = (0.70/k_star)^2
                    a_halo = (1 - (0.785/S8_lin)^2) / wl_fac
f80 lines 372-373:  S8_WL = S8_lin * sqrt(1 - a_halo * wl_fac)   ->  0.785 identically.
"""
import json, math
out = {"identity_scan": []}
for s8_lin in (0.70, 0.805, 0.8493, 0.95):
    for k_star in (0.1, 0.5, 2.0, 5.0):
        r = (0.70 / k_star) ** 2; wl = r / (1 + r)
        a_halo = (1 - (0.785 / s8_lin) ** 2) / wl
        s8_wl = s8_lin * math.sqrt(max(0.1, 1 - a_halo * wl))
        out["identity_scan"].append({"S8_lin": s8_lin, "k_star": k_star, "a_halo": a_halo, "S8_WL": s8_wl})
m = json.load(open("reruns/nvg_frontier80_pbh_s8_first_principles_and_planck_closure_audit_results.json"))["part_b_full_planck_desi_rsd_wl_closure"]["models_comparison"]
L, R, B = m["lcdm_ref"], m["nvg_c6_2pi_raw"], m["nvg_pure_bhl_feedback_only"]
terms = ("chi2_plik_615", "chi2_tau", "chi2_lensing_9", "chi2_desi_13", "chi2_rsd_8", "chi2_wl_s8", "chi2_shoes_h0")
out["budget_pureBHL_minus_LCDM"] = {t: B[t] - L[t] for t in terms}
out["budget_pureBHL_minus_LCDM"]["total_with_shoes"] = B["total_with_shoes"] - L["total_with_shoes"]
out["raw_NVG_minus_LCDM_with_shoes"] = R["total_with_shoes"] - L["total_with_shoes"]
out["raw_NVG_minus_LCDM_no_shoes"] = R["total_no_shoes"] - L["total_no_shoes"]
out["gain_from_hardwiring_WL_term"] = R["chi2_wl_s8"] - B["chi2_wl_s8"]
# same treatment for LCDM (WL term set to 0 by the same algebra; small lensing change ignored)
out["if_LCDM_gets_same_halo_algebra"] = {
    "delta_with_shoes": B["total_with_shoes"] - (L["total_with_shoes"] - L["chi2_wl_s8"]),
    "delta_no_shoes": B["total_no_shoes"] - (L["total_no_shoes"] - L["chi2_wl_s8"])}
out["n_extra_parameters_not_counted"] = "a_halo (solved to hit 0.785) and k_star = 0.50 (set by hand)"
json.dump(out, open("c37_s8wl_hardwired.json", "w"), indent=1)
print(sorted({round(r["S8_WL"], 12) for r in out["identity_scan"]}))
for k in ("budget_pureBHL_minus_LCDM", "raw_NVG_minus_LCDM_with_shoes", "raw_NVG_minus_LCDM_no_shoes", "gain_from_hardwiring_WL_term", "if_LCDM_gets_same_halo_algebra"):
    v = out[k]; print(k, {a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else round(v, 3))
