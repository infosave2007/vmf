#!/usr/bin/env python3
"""Verifier summary: decision under the rules of declared.json, built from the json files of v1..v7."""
import json
from pathlib import Path
J = lambda n: json.loads(Path(n).read_text())
v1, v2, v4, v4b, v4c, v5, v6, v6b, v7 = (J(n) for n in ("v1_b1_b2_numeric.json", "v2_xb_rootfind.json", "v4_single_fluid_w.json", "v4b_stiff_single.json",
                                                    "v4c_single_w_scan.json", "v5_longwave_rates.json", "v6_two_stage.json", "v6b_two_stage_ext.json", "v7_b5_budget.json"))
out = {}
out["B1"] = {"max |slope - claim| MS": max(abs(r["diff"]) for r in v1["MS_finite_k"]), "max |slope - claim| Bianchi": max(abs(r["diff"]) for r in v1["BianchiI"])}
out["B2"] = {"all_cells_ok": v1["all_cells_ok"], "log10(H_b/H_0)": v1["log10(H_b/H_0)"]}
out["B3"] = {"x_b": [r["x_b (root)"] for r in v2["rows"]], "x_b^(1/4)/(H_b/H_0)^(1/2)": [r["x_b^(1/4)/(H_b/H_0)^(1/2)"] for r in v2["rows"]],
             "N_sat": [r["N_sat = ln[a(x=1)/a_b]"] for r in v2["rows"]], "N_a GR radiation H_0 -> c/l": v2["N_a(GR, w=1/3, H_0 -> c/l) = 0.5 ln(H_b/H_0)"],
             "radiation runs (own code)": [{"x_b": r["x_b"], "G_pre": r["G_pre"], "G_post": r["G_post"], "min qdev before bounce / initial": None}
                                           for r in v4["runs"] if abs(r["w"] - 1 / 3) < 1e-9 and r["n"] == 128 and r["A"] == 1e-6]}
out["B4_longwave_law"] = [{"w": r["w"], "regime": r["regime"], "max_rel_diff_to_checker_law": r["max_rel_diff"], "max_abs_diff": r["max_abs_diff"]} for r in v5["rows"]]
single10 = [r for r in v4["runs"] if r["w"] == 10.0 and r["n"] == 128 and r["A"] == 1e-6]
out["B4_single_fluid_w10"] = [{"x_b": r["x_b"], "G_pre": r["G_pre"], "G_post": r["G_post"]} for r in single10]
out["B4_two_stage"] = {k: {"x_b": v["x_b"], "G_post": v["G_post (n=128)"], "coef": v["coef (n=128)"], "slope G_post": v["exponent d ln G_post/d ln x_b"]} for k, v in v6["summary"].items()}
out["B4_two_stage_ext_w10"] = [{"kind": r["kind"], "x_b": r["x_b"], "G_post": r["G_post"], "coef": r["coef"]} for r in v6b["runs"] if r["n"] == 128]
out["B4_single_fluid_scan_Gnet"] = [{"w": r["w"], "x_b": r["x_b"], "G_net": r.get("G_net"), "status": r["status"]} for r in v4c["runs"]]
g8 = [r for r in single10 if r["x_b"] == 1e8][0]["G_post"]
ts = v6["summary"]["P1, w_contr=10"]
rule = {"single fluid w=10: G_post(x_b=1e8) <= 10": bool(g8 <= 10), "two-stage w_c=10: G_post(x_b=1e8) <= 10": bool(ts["G_post (n=128)"][1] <= 10),
        "two-stage w_c=10: d ln G_post/d ln x_b <= 0.02": bool(max(ts["exponent d ln G_post/d ln x_b"]) <= 0.02),
        "saturated local rate for w = 1, 10, 50 measured (must be <= 0 to pass)": {r["w"]: r["measured"] for r in v5["rows"] if r["regime"].startswith("saturated") and r["w"] in ("1", "10", "50")}}
rule["DECISION 'w > 1 fixes task K in this model'"] = "FAIL"
out["declared_pass_fail_rule"] = rule
c_rad_V1 = v6["summary"]["V1, w_contr=1/3"]["coef (n=128)"][-1]; c_rad_P1 = v6["summary"]["P1, w_contr=1/3"]["coef (n=128)"][-1]
cV = [r["coef"] for r in v6b["runs"] if r["n"] == 128 and r["kind"] == "V1"][-1]; cP = [r["coef"] for r in v6b["runs"] if r["n"] == 128 and r["kind"] == "P1"][-1]
xb4 = [r["x_b^(1/4)"] for r in v2["rows"]]
out["input_reduction_by_w10_contraction"] = {"curvature type: coef radiation / coef w_c=10 at x_b=1e12 (checker's point)": c_rad_V1 / v6["summary"]["V1, w_contr=10"]["coef (n=128)"][-1],
    "curvature type at x_b=1e20 (my largest)": c_rad_V1 / cV, "density type at x_b=1e12": c_rad_P1 / v6["summary"]["P1, w_contr=10"]["coef (n=128)"][-1], "density type at x_b=1e20": c_rad_P1 / cP,
    "beta threshold 1.2/(coef x_b^(1/4)), w_c=10, coef at 1e20": [1.2 / (cV * x) for x in xb4], "beta threshold, radiation": [1.2 / (c_rad_V1 * x) for x in xb4],
    "note": "coefficients for w_c = 10 still drift slowly downwards with x_b (see v6b); thresholds are extrapolations over 25+ orders in x_b"}
out["B5"] = {"needed e-folds": sorted({round(r["contraction e-folds to the closed bounce"], 2) for r in v7["closed_bounce_starting_today_single_fluid"]}),
             "log10 x_b for w=10": [r["log10 x_b"] for r in v7["closed_bounce_starting_today_single_fluid"] if r["w"] == "10"],
             "log10 Planck": v7["log10(rho_Planck/rho_c) = log10[(8 pi/3)(l/l_P)^2]"], "alt": v7["fixed_density_bounce_alternative"]}
Path("v8_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("B1", "declared_pass_fail_rule", "input_reduction_by_w10_contraction")}, indent=1))
