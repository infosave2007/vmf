#!/usr/bin/env python3
"""Collect verdicts of the claims check into summary.json (numbers are read from the JSON files produced here)."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
n2 = json.loads((H/"n2_kh_spin.json").read_text()); n3 = json.loads((H/"n3_lvk_census.json").read_text()); n14 = json.loads((H/"n1n4_numbers.json").read_text())
curve = {str(r["M_sun"]): {"a_hor": round(r["a_hor"], 4), "a_Kerr_eq_eta": round(r["a_Kerr_eq_eta"], 4), "a_Kerr_eq_r": round(r["a_Kerr_eq_r"], 4),
                           "quoted": r.get("quoted_in_claim")} for r in n2["curve_ell_NVG"]}
S = {
 "rule": "TRUE only if reproduced from repo scripts/results or read in a source; see declared.json",
 "N1": {"verdict": "PARTLY TRUE",
        "N1a_Kerr_has_unstable_Cauchy_horizon": "TRUE (read: arXiv 1805.02675 Sec. 2, 2101.05006 abstract and Sec. 2; Poisson-Israel 1990 itself not read, not on arXiv); Kerr kappa-/kappa+ = r+/r- computed here",
        "N1b_no_worse_than_GR": "PARTLY TRUE: same class (unbounded curvature, finite tidal deformation); task I formula gives exp(4 kappa- v) before saturation versus exp(2 kappa- v) GR-type term; no GR control run exists",
        "N1c_exterior_unaffected": "TRUE for objects with a horizon (task I and verifier: exterior anchors untouched); but the claim that nothing in NVG depends on the interior is FALSE: see interior-dependent file list in the report",
        "N1d_horizonless": "task I says nothing about M < M_crit; no inner horizon there, but no horizon hides the core either",
        "kappa_ratio_Hayward": {str(r["M_sun"]): round(r["kappa_minus_over_kappa_plus"], 3) for r in n14["hayward_inner_horizon"]},
        "efold_microsec_Hayward": {str(r["M_sun"]): round(r["efold_time_1_over_kappa_minus_microsec"], 3) for r in n14["hayward_inner_horizon"]},
        "kerr_10Msun": [r for r in n14["kerr_GR_inner_horizon"] if r["M_sun"] == 10]},
 "N2": {"verdict": "PARTLY TRUE",
        "nine_sources": {k: f'{v["n_pass"]}/{v["n"]}' for k, v in n2["nine_sources"].items()},
        "curve": curve,
        "definition_of_quoted_numbers": "Kerr-equivalent spin by efficiency eta at a -> a_hor (NOT the horizon threshold a_hor)",
        "max_abs_diff_quoted_vs_aK_eta": max(abs(r["diff_vs_aK_eta"]) for r in n2["curve_ell_NVG"] if "quoted_in_claim" in r),
        "GR_passes_same_test": "9/9 (by construction: the intervals are Kerr fits)",
        "smallest_ell_with_one_FAIL_km": n2["smallest_ell_with_one_FAIL_km"],
        "ratio_to_ell_NVG": n2["smallest_ell_with_one_FAIL_km"]/n2["inputs"]["ell_km"],
        "ell_fail_per_object": n2["ell_fail_per_object"],
        "sources_below_6Msun": n2["sources_below_6Msun"],
        "rotating_metric": "Newman-Janis type-I recipe (read: arXiv 1302.6075 abstract and Sec. 3), not derived from any action",
        "horizonless_above_threshold": "computed here: for a slightly above a_hor the efficiency exceeds the curve; further above, stable circular orbits with E < 0 exist until circular orbits end (edge values not converged)"},
 "N3": {"verdict": "PARTLY TRUE (count TRUE; no discriminating power against GR)",
        "unique_events": n3["unique_events"], "heavy": n3["heavy_gt10"], "heavy_with_horizon_a0.88": n3["heavy_with_horizon_at_a0.88"],
        "GR": n3["GR_ell0_heavy_with_horizon"], "lightest_heavy": n3["lightest_heavy"],
        "M_threshold_Msun": n3["M_threshold_Msun_at_ell_NVG"], "ell_first_fail_km": n3["ell_first_fail_km"],
        "ell_first_fail_over_ell_NVG": n3["ell_first_fail_over_ell_NVG"]},
 "N4": {"verdict": "PARTLY TRUE",
        "N4a_solar_margins_log10": n14["margin_range_log10"], "solar_detail": n14["solar_system_margins"],
        "N4b_M_crit": n14["M_crit_Hayward_Msun"], "M_crit_alternatives": n14["M_crit_alternatives_from_repo_reports"],
        "NS_Mmax_on_tower_from_G": {"TW99_GR": 2.076, "TW99_GH": 2.400, "TW99_GC": 2.433, "Bridge8_GR": 2.097, "Bridge8_GH": 2.373, "Bridge8_GC": 2.394},
        "N4c_bounce_radius_km": n14["bounce_radius_km"],
        "task_K": "bounce itself passes; post-bounce phase FAILS (thresholds 3.5e-12..8.6e-11 versus observed 1e-5, extrapolated)"},
 "N5": {"verdict": "the review statement is restated exactly; the five external claims as quoted do not dispute any specific item of it",
        "review_table": {"HOLDS_NEW": 0, "HOLDS_BUT_KNOWN": 29, "PARTIAL": 32, "FIT_OR_CIRCULAR": 34, "ERROR": 16, "UNCLEAR": 1, "total": 112}},
 "not_done": ["external analysis text itself not available (only the five claims as quoted in the task)",
              "Poisson-Israel 1990 not read", "no spectral refit in the Kerr-Hayward metric", "measured remnant spins of LVK events not used (not in the CSV)",
              "heaviest-NS / lightest-BH data not downloaded; only numbers present in repo reports are used",
              "horizonless-orbit result (N2) is from one code, not independently verified",
              "papers 2205.13556 and 2303.03562 read only as abstracts"]
}
(H/"summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
print(json.dumps({k: (v["verdict"] if isinstance(v, dict) and "verdict" in v else "") for k, v in S.items()}, indent=1, ensure_ascii=False))
print(json.dumps(S["N2"]["curve"], indent=0)[:1500])
