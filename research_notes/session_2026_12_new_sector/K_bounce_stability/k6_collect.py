#!/usr/bin/env python3
"""K step 6: collect, extrapolate, apply the decision rule of declared.json.  No new evolution is done here."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ld = lambda n: json.loads((HERE / n).read_text())
dec, k1, k2, k3, k4, k5 = ld("declared.json"), ld("k1_derive.json"), ld("k2_homog.json"), ld("k3_scan.json"), ld("k4_linear.json"), ld("k5_nonlinear.json")
k7 = ld("k7_stiff.json") if (HERE / "k7_stiff.json").exists() else None
S = {}

# ---------------------------------------------------------------- 1. derivation and validation
S["derivation"] = {"EL_all_match (80 exact comparisons, n = 1..4 and mixed tower, two off-shell backgrounds)": k1["EL_all_match"],
                   "flux_flux_coefficient": k1["flux_flux_coefficient_in_sigma_uv (task I has 64)"],
                   "GH_K2_formula_residual": k1["GH_K2_formula_residual"]}
rows = []
for row in k2["rows"]:
    ref = row["runs"][2]
    rows.append({"x_b": row["x_b"], "a_b_exact_km": row["a_b_exact_km"], "a_b_num_km": ref["a_b_km"], "a_b_rel_err": ref["a_b_rel_err"],
                 "x_b_rel_err": ref["x_b_rel_err"], "K_at_bounce": ref["K_at_bounce"], "K_at_bounce_exact": row["K_at_bounce_exact"],
                 "Kmax_window": ref["Kmax_window"], "eta_b_minus_quadrature": ref["eta_bounce_err"],
                 "a_b change rtol 1e-9 -> 1e-13, 1e-11 -> 1e-13": row["convergence"]["a_b: |rtol 1e-9 - 1e-13|, |1e-11 - 1e-13|"]})
S["homogeneous_validation"] = {"rows": rows, "all_K_below_24": k2["all_K_below_24"]}

# ---------------------------------------------------------------- 2. declared set
REQ = [10.0, 1e2, 1e3, 1e4]
AMP = [1e-2, 1e-5, 1e-8]
def get(xb, prof, A, setting="Nc=128,rtol=1e-11"):
    return k3["runs"].get(f"xb={xb:g}|{prof}|A={A:g}", {}).get(setting)
req = {"declared_positive_A": {"Kmax": 0.0, "n_cases": 0, "all_done": True, "max_rel_spread_K": 0.0, "max_rel_spread_contrast_end": 0.0, "max_rel_spread_qdev_end": 0.0},
       "sign_flipped_A (added after the declaration)": {"Kmax": 0.0, "n_cases": 0, "all_done": True, "cases_above_100": [], "cases_not_done": []}}
table_req = []
for xb in REQ:
    for prof in ("P1", "P2", "P3", "V1"):
        for A in AMP:
            for sg, lab in ((1, "declared_positive_A"), (-1, "sign_flipped_A (added after the declaration)")):
                key = f"xb={xb:g}|{prof}|A={sg * A:g}"
                d = k3["runs"][key]
                c = k3["convergence"][key]
                st = [v["status"] for v in d.values()]
                R = req[lab]
                R["n_cases"] += 1
                if not all(s_ == "done" for s_ in st):
                    R["all_done"] = False
                    Kv = [v.get("Kmax_window") for v in d.values()]
                    if sg == -1:
                        R["cases_not_done"].append({"case": key, "status": st, "Kmax_reached (not converged)": Kv, "Kmax_pre_bounce": [v.get("Kmax_pre_bounce") for v in d.values()], "beta": list(d.values())[0].get("beta")})
                    continue
                ref = d["Nc=128,rtol=1e-11"]
                R["Kmax"] = max(R["Kmax"], ref["Kmax_window"])
                if sg == 1:
                    R["max_rel_spread_K"] = max(R["max_rel_spread_K"], c["Kmax_window"]["rel_spread"])
                    R["max_rel_spread_contrast_end"] = max(R["max_rel_spread_contrast_end"], c["contrast_end"]["rel_spread"])
                    R["max_rel_spread_qdev_end"] = max(R["max_rel_spread_qdev_end"], c["qdev_end"]["rel_spread"])
                    table_req.append({"x_b": xb, "prof": prof, "A": A, "Kmax_window": ref["Kmax_window"], "Kmax_pre_bounce": ref["Kmax_pre_bounce"],
                                      "K_homogeneous_sup": 12 * ((xb * (xb - 1) / (1 + xb) ** 2) ** 2 + (xb / (1 + xb)) ** 2),
                                      "contrast_at_bounce": ref["contrast_at_bounce"], "contrast_end": ref["contrast_end"],
                                      "qdev_at_bounce": ref["qdev_at_bounce"], "qdev_end": ref["qdev_end"],
                                      "eps_ratio_min": ref["eps_ratio_min"], "eps_ratio_max": ref["eps_ratio_max"],
                                      "grad_local_max": ref["grad_local_max"], "Gam_sign_changes_max": ref["Gam_sign_changes_max"],
                                      "tail_max": ref["tail_max"], "cM": ref["cM_max"], "cP": ref["cP_max"], "cH": ref["cH_max"],
                                      "rel_spread_K": c["Kmax_window"]["rel_spread"], "rel_spread_qdev_end": c["qdev_end"]["rel_spread"]})
                elif ref["Kmax_window"] > 100:
                    R["cases_above_100"].append({"case": key, "Kmax": ref["Kmax_window"], "beta": ref.get("beta")})
S["required_set"] = req
S["required_set_table"] = table_req

# larger x_b, declared amplitudes
big = []
for xb in (1e6, 1e8, 1e10, 1e12):
    for prof in ("P1", "P2", "P3", "V1"):
        for A in AMP:
            for sg in (1, -1):
                key = f"xb={xb:g}|{prof}|A={sg * A:g}"
                d = k3["runs"][key]
                st = [v["status"] for v in d.values()]
                ref = d["Nc=128,rtol=1e-11"]
                c = k3["convergence"][key]
                row = {"x_b": xb, "prof": prof, "A": sg * A, "status": st, "beta": ref.get("beta"), "A_x_b^(1/4)": A * xb ** 0.25}
                if all(s_ == "done" for s_ in st):
                    row.update({"Kmax_window": ref["Kmax_window"], "Kmax_pre_bounce": ref["Kmax_pre_bounce"], "contrast_at_bounce": ref["contrast_at_bounce"],
                                "contrast_end": ref["contrast_end"], "qdev_end": ref["qdev_end"], "qmin_window": ref["qmin_window"],
                                "rel_spread_K": c["Kmax_window"]["rel_spread"], "rel_spread_qdev_end": c["qdev_end"]["rel_spread"],
                                "converged (spread of qdev_end < 1e-2)": bool(c["qdev_end"]["rel_spread"] < 1e-2)})
                else:
                    row.update({"Kmax_reached (not converged)": [v.get("Kmax_window") for v in d.values()],
                                "Kmax_pre_bounce": [v.get("Kmax_pre_bounce") for v in d.values()], "t_bounce": [v.get("t_bounce") for v in d.values()]})
                big.append(row)
S["larger_x_b_table"] = big
S["pre_bounce"] = {
    "max K before the bounce over all converged runs of k3 and k5": float(max([r_["Kmax_pre_bounce"] for r_ in table_req]
        + [r_["Kmax_pre_bounce"] for r_ in big if isinstance(r_.get("Kmax_pre_bounce"), float)]
        + [r_["Kmax_pre_bounce"] for r_ in k5["summary"] if r_.get("Kmax_pre_bounce") and all(s_ == "done" for s_ in r_["status"])])),
    "note": "all converged runs have K ell^4 <= 24.02 up to and through the bounce; runs with beta >= 1e3 lose convergence before the bounce and are not counted"}

# ---------------------------------------------------------------- 3. linear laws
S["linear_theory"] = {
    "local_rate: max |numerical - (x-1)/(x+1)| where the mode is longer than 10 ell": k4["a_max_abs_diff_for_a_over_ell_gt_10"],
    "local_rate: max relative difference": k4["a_max_rel_diff_for_a_over_ell_gt_10"],
    "conformal_oscillator: max deviation / max|D| over excited harmonics n = 3..6": k4["b_max_relative_deviation_excited_modes"],
    "scaling_table": k4["c_scaling_with_x_b"], "curvature_mode_table": k4["c_curvature_mode_V1"],
}
cpref = {}
for prof in ("P1", "P2", "P3"):
    r_ = [s_ for s_ in k4["c_scaling_with_x_b"] if s_["prof"] == prof and s_["x_b"] == 1e12][0]
    cpref[prof] = r_["qdev_end/(amp x_b^(1/4))"]
S["linear_theory"]["prefactor c in max|q-1|(x=1, expanding) = c A x_b^(1/4), at x_b = 1e12"] = cpref
exps = {}
for prof in ("P1", "P2", "P3", "V1"):
    exps[prof] = {f"{s_['x_b']:g}": s_.get("exponent dlnG/dln x_b vs previous x_b") for s_ in k4["c_scaling_with_x_b"] if s_["prof"] == prof and s_["qdev_end/amp"] * s_["amplitude_used (A or beta)"] < 0.3}
S["linear_theory"]["exponent d ln G / d ln x_b between neighbouring x_b (analytic asymptote 0.25)"] = exps
crit = {}
for prof, d in exps.items():
    vals = {k: v for k, v in d.items() if v is not None}
    crit[prof] = {"within_20pct": [k for k, v in vals.items() if abs(v / 0.25 - 1) <= 0.2], "outside_20pct": [k for k, v in vals.items() if abs(v / 0.25 - 1) > 0.2]}
S["declared_control_criterion"] = {
    "text": dec["decision_rule"]["extrapolation_is_called_controlled_only_if"],
    "exponent test by x_b (upper x_b of each pair)": crit,
    "pointwise rate test": "met (max relative difference %.3f where a > 10 ell)" % k4["a_max_rel_diff_for_a_over_ell_gt_10"],
    "integrated growth factor G against the local-law factor": "NOT within 20 %: G/G_local = 0.67 (P1), 0.32 (P2), 0.41 (P3) at large x_b; the constant is set near the bounce, where the mode is of the size of the curvature radius and the local law does not apply",
    "nonlinear regime reached with convergence": True,
    "assessment": "met asymptotically (x_b >= 1e6: exponent within 7 %, 1e10-1e12: within 2 %); not met for x_b <= 1e4, where the quasi-de Sitter phase is shorter than 2.3 e-folds. The extrapolation of the linear growth is therefore controlled by the analytic law plus its numerical confirmation at large x_b, not by the small universes of the required set.",
}

# ---------------------------------------------------------------- 4. nonlinear regime
nl = []
for row in k5["summary"]:
    done = all(s_ == "done" for s_ in row["status"])
    kp = row.get("K_peak") or {}
    f = row.get("first_K_gt_100")
    xb = float(row["case"].split("xb=")[1])
    nl.append({"case": row["case"], "s": row["s"], "beta": row.get("beta"), "all_done": done, "Kmax (Nc 128 / 256 / 128 tight)": row["Kmax_window (128/256/128 tight)"],
               "rel_spread": row["Kmax_rel_spread"], "converged": bool(done and row["Kmax_rel_spread"] is not None and row["Kmax_rel_spread"] < 1e-2),
               "Kmax_pre_bounce": row["Kmax_pre_bounce"], "x_at_peak": kp.get("x"), "u_at_peak": kp.get("u"), "peak_after_bounce": kp.get("after_bounce"),
               "K/(36 eps^6 x^4)": row.get("K/(36 eps^6 x^4) at the peak"), "x_peak/s^4": row.get("x_peak/s^4"),
               "local e-folds after the bounce when K first exceeds 100": (0.25 * np.log(xb / f["x_at_K"])) if (f and f.get("after_bounce")) else None,
               "x when K first exceeds 100": f["x_at_K"] if f else None,
               "qmin": row["qmin_window"], "Gam_sign_changes_max": row["Gam_sign_changes_max"], "contrast_end": row["contrast_end"]})
S["nonlinear_table"] = nl
conv_viol = [r_ for r_ in nl if r_["converged"] and r_["Kmax (Nc 128 / 256 / 128 tight)"][1] > 100]
S["nonlinear_summary"] = {
    "converged runs with K ell^4 > 100": len(conv_viol),
    "all of them have the peak after the bounce": bool(all(r_["peak_after_bounce"] for r_ in conv_viol)),
    "largest converged K ell^4": max(r_["Kmax (Nc 128 / 256 / 128 tight)"][1] for r_ in conv_viol),
    "smallest s with K > 100 (P1, P2, P3)": {p: min(r_["s"] for r_ in conv_viol if r_["case"].startswith(p)) for p in ("P1", "P2", "P3")},
    "largest s with K < 100 on the unstable sign (P1 A>0, P2, P3 A>0)": {
        p: max([r_["s"] for r_ in nl if r_["case"].startswith(p) and r_["converged"] and r_["Kmax (Nc 128 / 256 / 128 tight)"][1] < 100 and "A=-" not in r_["case"]] or [None]) for p in ("P1", "P2", "P3")},
    "same s, different (A, x_b), P1": {f"s={s0:.3g}": {r_["case"]: r_["Kmax (Nc 128 / 256 / 128 tight)"][1] for r_ in nl if r_["case"].startswith("P1|A=0") and abs(r_["s"] / s0 - 1) < 0.01 and r_["converged"]}
                                       for s0 in (1.778, 3.162, 5.623, 10.0)},
    "stable sign (P1, P3 with A < 0, V1 with beta > 0)": "K stays 24 (q > 1 everywhere), but the density contrast at x = 1 is of order s to s^2 (up to 360 in the runs)",
}
# K growth exponent in s for P1, A = 1e-2
p1 = sorted([(r_["s"], r_["Kmax (Nc 128 / 256 / 128 tight)"][1]) for r_ in nl if r_["case"].startswith("P1|A=0.01|") and r_["converged"] and r_["Kmax (Nc 128 / 256 / 128 tight)"][1] > 100])
S["nonlinear_summary"]["P1 A=1e-2: d ln Kmax / d ln s between neighbouring runs (analytic expectation 16)"] = [float(np.log(p1[i + 1][1] / p1[i][1]) / np.log(p1[i + 1][0] / p1[i][0])) for i in range(len(p1) - 1)]

# ---------------------------------------------------------------- 5. extrapolation to our universe
ELL_M = 2201.7
LP_M = 1.616255e-35
ours = []
c1 = cpref["P1"]
xs4 = {p: [r_["x_peak/s^4"] for r_ in nl if r_["case"].startswith(p + "|A=0.01") and r_["converged"] and r_.get("x_peak/s^4")][-1] for p in ("P1", "P2")}
xf4 = {}
for p in ("P1", "P2"):
    r_ = [r_ for r_ in nl if r_["case"].startswith(p + "|A=0.01") and r_["converged"] and r_.get("x when K first exceeds 100")][-1]
    xf4[p] = r_["x when K first exceeds 100"] / r_["s"] ** 4
for OmK, xb, ef in ((-0.0005, 5.49e47, 27.48), (-0.002, 3.43e46, 26.79), (-0.01, 1.37e45, 25.98)):
    for A in (1e-5,):
        s = A * xb ** 0.25
        row = {"Omega_K": OmK, "x_b (from task H, repo)": xb, "efolds (repo)": ef, "amplitude A": A, "s = A x_b^(1/4)": s,
               "eps at the bounce 1/(1+x_b)": 1 / (1 + xb),
               "linear max|q-1| at x = 1 (expanding), c s": {p: cpref[p] * s for p in cpref},
               "curvature-type data: beta = A x_b^(1/2) if A is a relative perturbation of the expansion rate at x = 1": A * xb ** 0.5}
        for p in ("P1", "P2"):
            xfirst = xf4[p] * s ** 4
            xpk = xs4[p] * s ** 4
            row[p] = {"x when K first exceeds 100 (law x = %.3g s^4)" % xf4[p]: xfirst,
                      "e-folds after the bounce when K first exceeds 100": 0.25 * np.log(xb / xfirst),
                      "x at the peak (law x = %.3g s^4)" % xs4[p]: xpk,
                      "formal peak K ell^4 = 36 eps^6 x^4 with u = 1.32": 36 * (1 / 2.32) ** 6 * xpk ** 4,
                      "formal peak K in Planck units (K l_P^4)": 36 * (1 / 2.32) ** 6 * xpk ** 4 * (LP_M / ELL_M) ** 4}
        ours.append(row)
S["our_universe_extrapolation"] = {
    "rows": ours,
    "Planck curvature in units of ell^-4": (ELL_M / LP_M) ** 4,
    "status": "extrapolated: the threshold (c s of order 1) uses the linear law verified up to x_b = 1e12 (1e14 for one run); the peak value uses K ~ s^16 verified for s <= 17.8 only and is formal",
    "range actually computed": "s <= 17.8 (converged), x_b <= 1e13 (1e14 for one case), i.e. at most 7.5 of the 26-27.5 e-folds",
}

# ---------------------------------------------------------------- 6. supplementary stiff fluid
if k7:
    S["supplementary_stiff"] = {
        "homogeneous": k7["homogeneous"],
        "max K over perturbed runs": float(max(max(r_["Kmax_window"] for r_ in row["runs"]) for row in k7["perturbed"])),
        "all done": bool(all(r_["status"] == "done" for row in k7["perturbed"] for r_ in row["runs"])),
        "largest A x_b^(1/2) reached": float(max(row["A_x_b^(1/2)"] for row in k7["perturbed"])),
        "qdev_end/qdev_bounce (A = 1e-5)": {f"{row['prof']} x_b={row['x_b']:g}": (row["runs"][1]["qdev_end"] / row["runs"][1]["qdev_at_bounce"]) for row in k7["perturbed"] if row["A"] == 1e-5 and row["runs"][1]["qdev_end"]},
        "statement": "no violation in the range reached; the nonlinear regime was not reached, so the stiff case neither confirms nor contradicts the primary outcome",
    }

# ---------------------------------------------------------------- 7. decision
cond_required = bool(req["declared_positive_A"]["all_done"] and req["declared_positive_A"]["Kmax"] < 100)
viol_post = bool(len(conv_viol) > 0 and all(r_["peak_after_bounce"] for r_ in conv_viol))
ours_in_regime = bool(all(min(r_["linear max|q-1| at x = 1 (expanding), c s"].values()) > 10 for r_ in ours))
pre_ok = bool(S["pre_bounce"]["max K before the bounce over all converged runs of k3 and k5"] < 100)
if cond_required and not viol_post:
    verdict, flag = "SURVIVES", None
elif viol_post and ours_in_regime and pre_ok:
    verdict, flag = "FAILS", "POST_BOUNCE"
elif not pre_ok:
    verdict, flag = "FAILS", "PRE_BOUNCE"
else:
    verdict, flag = "OPEN", None
S["decision"] = {
    "rule": dec["decision_rule"],
    "inputs": {
        "required set, declared amplitudes (A > 0): all K ell^4 < 100 with convergence": cond_required,
        "max K ell^4 in the required set (A > 0)": req["declared_positive_A"]["Kmax"],
        "converged violations exist and all are after the bounce": viol_post,
        "K ell^4 before and through the bounce below 100 in every converged run": pre_ok,
        "our universe (A = 1e-5) lies above the measured threshold c s ~ 1.2 by": [min(r_["linear max|q-1| at x = 1 (expanding), c s"].values()) for r_ in ours],
    },
    "verdict": verdict, "flag": flag,
    "plain": "The contraction and the bounce itself are passed (K ell^4 <= 24.02 in every converged run). The failure is on the expanding quasi-de Sitter branch: the tilt mode q - 1 grows like a, and where q goes to zero the screening is lost. By the task's literal FAILS wording ('before the bounce') the failure condition is NOT met; FAILS is returned by the clause for the expanding side that was fixed in declared.json before any run.",
    "open_sub_items": [
        "expansion-type data with beta >= 1e3: the code loses convergence before the bounce (no verdict for that sub-case)",
        "expansion-type data with beta > 0 of order 3-100: bounce passed with K = 24, later failure of the spectral code in the low-density region (x ~ 1e-4), unresolved",
        "A = 1e-8 at x_b >= 1e10: round-off limited, not converged, not used",
        "declared 20 % control criterion met only asymptotically (see declared_control_criterion)",
    ],
}
S["deviations_from_declaration"] = [
    "Sign-flipped amplitudes (A < 0) were added after the declaration; they are flagged everywhere. For V1 the sign decides whether q < 1 (unstable) or q > 1.",
    "Extra amplitudes 1e-1 (declared as extra) and 1e-3 (not declared) and x_b = 1e13, 1e14 (declared list ends at 1e12) were used only to test that the outcome depends on s = A x_b^(1/4).",
    "The library was changed after the first exploratory runs: time-step cap, bounce and end located by bisection on the dense output, sub-step sampling of K, pole-interpolated contrast, probes. The production scripts k2-k5 were (re)run with the final library.",
    "k1_derive.py: a coefficient slip in my off-shell angular identity (h'' calD/8 instead of /2) was found by the check itself and corrected; the evolution code used the correct GH formula from the start (it reproduces the coefficient 64 of task I).",
    "Exploratory runs (same code, scratch scripts) preceded the production scripts; no decision rule was changed after them.",
    "The supplementary stiff case was run only in the linear regime.",
]
(HERE / "summary.json").write_text(json.dumps(S, indent=1, default=float))
print(json.dumps({k: S[k] for k in ("derivation", "required_set", "pre_bounce", "nonlinear_summary", "declared_control_criterion")}, indent=1, default=float))
print(json.dumps(S["our_universe_extrapolation"], indent=1, default=float))
print(json.dumps(S["decision"]["inputs"], indent=1, default=float), S["decision"]["verdict"], S["decision"]["flag"])
