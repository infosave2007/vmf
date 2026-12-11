#!/usr/bin/env python3
"""Task J: collect the grades and apply the decision rule of declared.json mechanically."""
import json

j0 = json.load(open("j0_reduction.json"))
j1 = json.load(open("j1_minkowski.json"))
j2 = json.load(open("j2_flrw.json"))
j3 = json.load(open("j3_hayward.json"))
j4 = json.load(open("j4_tensor_A.json"))
j5 = json.load(open("j5_qnm_surrogate.json"))

xs = list(j2["summary_over_x"].keys())
B_flrw = {x: j2["summary_over_x"][x]["B_hayward"]["grade"] for x in xs}
B2_flrw = {x: j2["summary_over_x"][x]["B_n2"]["grade"] for x in xs}
A_flrw = {x: [j2["summary_over_x"][x][k]["grade"] for k in ("A_Z3", "A_Z4", "A_Z5")] for x in xs}
pts = list(j3["hayward"].keys())
B_hay = {p: {fam: j3["hayward"][p][fam]["B_hayward"]["grade"] + " (" + j3["hayward"][p][fam]["B_hayward"]["first_failed_test"] + ")" for fam in ("generic", "axial")} for p in pts}
A_hay = {p: {fam: j3["hayward"][p][fam]["A_Z3"]["grade"] + " (" + j3["hayward"][p][fam]["A_Z3"]["first_failed_test"] + ")" for fam in ("generic", "axial")} for p in pts}

pol = j2["D4_polarisation_vs_direct"]
A_cone_fail = any(abs(float(pol[k]["Q_generic(hT) via A"]) - float(pol[k]["direct eps^2 coefficient on the tensor ray (no h2)"])) > 1e-6 * abs(float(pol[k]["Q_generic(hT) via A"])) for k in pol)

primary = {
    "step0_reduction": "PASS" if j0["pass"] else "FAIL",
    "a_Minkowski": {"n2_term": j1["grades"]["B_n2_term"], "evidence": "L_n2/eps^2 grows like ln(eps) (slope = -logcoef*ln10 to 5 digits), log coefficient and the rest are not quadratic forms (parallelogram defects 2.27 and 1.42); lifted psi is non-additive at first order (defect 0.68) and negative on 22 of 40 random directions"},
    "b_radiation_FLRW": {"resummed": B_flrw, "n2_term": B2_flrw, "evidence": "D1 and D2 pass for generic directions, D3 fails: the eps^2 coefficient exists but is not a quadratic form (parallelogram defect ~1.3); on a single tensor mode even the value (D1) differs from the spherical one and depends on the second-order perturbation"},
    "c_Hayward_exterior": {"resummed": B_hay, "evidence": "D1 fails: the limit of the Lagrangian for eps -> 0 depends on the direction of the perturbation (generic and axial), relative spread 1e-4 (10 GM) to 6e-2 (1.05 r_plus)"},
}
strong = (primary["a_Minkowski"]["n2_term"] == "UNDEFINED_STRONG" or any(v == "UNDEFINED_STRONG" for v in B_flrw.values())
          or any("UNDEFINED" in g for p in B_hay.values() for g in p.values()))
outcome = "OUTCOME_1" if (strong and primary["step0_reduction"] == "PASS") else "CHECK_MANUALLY"

sc = j4["radiation_scan"]
secondary = {
    "step0_reduction": "PASS" if j0["pass"] else "FAIL",
    "a_Minkowski": "DEFINED at quadratic order (Z_n = O(eps^3), quadratic action = Einstein-Hilbert, massless graviton only); cubic order is not a cubic form",
    "b_radiation_FLRW": {"generic_D1_D3": A_flrw, "D4_single_tensor_mode": "FAIL" if A_cone_fail else "PASS",
                         "grade": "UNDEFINED_ON_CONE" if A_cone_fail else "DEFINED"},
    "c_Hayward_exterior": A_hay,
    "sub_verdict": "A_OUTCOME_1 (weak form on FLRW, strong form on the Hayward and Schwarzschild exteriors)",
    "conditional_tensor_sector_of_generic_form": {
        "A_tt^2_coefficient": "0 to 1e-26 (second order in time, no extra tensor mode)",
        "G_T_equals_h'(H^2)": {x: [sc[x]["G_T"], sc[x]["for_comparison_h'(psi) of this tower"]] for x in sc},
        "F_T": {x: sc[x]["F_T"] for x in sc}, "c_T^2": {x: sc[x]["c_T^2=F_T/G_T"] for x in sc},
        "F_T_zero_at_x": j4["F_T_zero_crossing_x"], "g2_zero_at_x": j4["g2_zero_crossing_x"],
        "conditional_sub_verdict": "would be OUTCOME_2-like: F_T < 0 (c_T^2 < 0) for x > " + j4["F_T_zero_crossing_x"],
        "BBN": j4["BBN_T=1MeV"], "today": j4["today_LCDM"]},
}
summary = {"task": "J", "outcome_primary_action_B": outcome, "primary": primary, "secondary_action_A": secondary,
           "c_T_primary": "not defined (no quadratic action); GW170817 cannot be checked from the 4D action of GH",
           "qnm": {"from_4D_action": "not computable: axial quadratic action does not exist on the Hayward exterior", "surrogate": j5["l=2_n=0"]["10"]},
           "not_done": ["scalar modes on FLRW", "alternative lifts of 2602.16773 (footnote eliminations)", "symbolic closed form of the tensor action of action A (numerical extraction only, cross-checked on GR, Gauss-Bonnet, R^2 and Z_3)",
                        "polar perturbations and any dynamics on the black-hole exterior", "Leaver-accuracy QNM"]}
json.dump(summary, open("j_summary.json", "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("outcome_primary_action_B", "c_T_primary")}, indent=1))
print(json.dumps(secondary["b_radiation_FLRW"]["grade"]), A_cone_fail)
