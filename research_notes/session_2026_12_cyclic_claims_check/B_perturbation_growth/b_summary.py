#!/usr/bin/env python3
"""Collect verdicts and key numbers of group B (no new calculation)."""
import json
from pathlib import Path
b12 = json.loads(Path("b1_b2_exponents_table.json").read_text())
b3 = json.loads(Path("b3_xb_coincidence.json").read_text())
b4 = json.loads(Path("b4_local_law.json").read_text())
n1 = json.loads(Path("b4_numeric_w.json").read_text())["runs"]
n2 = json.loads(Path("b4_numeric_w_extra.json").read_text())["runs"]
sw = json.loads(Path("b4_numeric_switch_ext.json").read_text())["runs"]
b5 = json.loads(Path("b5_contraction_budget.json").read_text())
def pick(runs, **kw):
    return [r for r in runs if all(abs(r.get(k, 1e300) - v) <= 1e-9 * max(1.0, abs(v)) if isinstance(v, float) else r.get(k) == v for k, v in kw.items())]
single = []
for r in n1 + n2:
    if r.get("status") == "done" and r.get("Nc") == 128:
        single.append({k: r.get(k) for k in ("w", "x_b", "A", "efolds_each_side", "qdev_initial", "qdev_at_bounce", "qdev_end")} |
                      {"G_pre": r.get("G_pre", r.get("G_pre = qdev_bounce/qdev_initial")), "G_post": r.get("G_post", r.get("G_post = qdev_end/qdev_bounce")),
                       "G_post_local_law": r.get("G_post_local_law", r.get("G_post local law")), "cM_max": r.get("cM_max")})
switch = [{k: r.get(k) for k in ("w_contraction", "x_b", "prof", "A", "beta", "G_pre", "G_post", "G_total", "qdev_end/(amp x_b^(1/4))", "stage1_status", "stage2_status")}
          for r in sw if r.get("Nc") == 128]
out = {
 "verdicts": {"B1": "TRUE", "B2": "TRUE", "B3": "FALSE", "B4": "PARTLY_TRUE", "B5": "PARTLY_TRUE", "B_repo_field": "FALSE (no such potential in the repo)"},
 "declared_rule_w_gt_1_fixes_task_K": {"result": "FAIL",
   "analytic": "lambda(x,w) = 3w - (3/2)(1+w)/(1+x) > 0 for all x > 1 when w > 1/3; saturated limit 3w (w = 10: 30 per e-fold of expansion)",
   "numeric single fluid w = 10": "G_post = 8.8e3 at x_b = 1e6 (converged), >= 1e6 at x_b = 1e8 (noise limited); local rates 23-30 against 30",
   "numeric two-stage (w = 10 contraction, radiation expansion)": "G_post = 1.88, 5.97, 18.9, 60.0 at x_b = 1e6, 1e8, 1e10, 1e12; scaling x_b^0.25",
   "note": "w = 10 with x_b = 1e4 is not a valid background (needs x_b > 9.3e4 to start at x = 1); replaced by 1e6"},
 "B2_all_cells_ok": b12["all_cells_ok"], "B2_log10_ratio": b12["claimed_log10_ratio_22.79_vs_mine"],
 "B3_rows": [{k: r[k] for k in ("Omega_K", "x_b (mine)", "mine/repo", "x_b^(1/4)", "x_b^(1/4) / (H_b/H_0)^(1/2)", "x_b^(1/2) / (H_b/H_0)")} for r in b3["rows"]],
 "lambda_table": b4["lambda_table"], "single_fluid_runs_Nc128": single, "two_stage_runs_Nc128": switch,
 "B5_budget_Omega_K=-0.002": b5["hayward_closed_bounce_budget"][1], "B5_Delta_N": b5["Delta_N = N_exp - N_a"],
 "beta_thresholds": b5.get("beta thresholds, extrapolated with x_b^(1/4)"),
 "literature_fetched": ["hep-th/0312009 (abstract + PDF)", "0806.1245 (abstract + PDF)", "1904.08022 (abstract + PDF)", "hep-th/0411270 (abstract)", "hep-ph/0106153 (abstract)",
                        "0808.0542 (abstract)", "2006.01172 (abstract)", "hep-th/0702153 (abstract)", "hep-th/0109004 (abstract)", "1406.2790 (abstract)", "hep-th/0109050 (abstract)", "astro-ph/0404480 (abstract)"],
 "repo_potential": {"README_RU.md:32": "U_W(W) = (lambda_W/4)(W^2 - W0^2)^2, non-negative double well",
                    "verification/nvg_unified_gravity_bridge_audit.py:903-905": "external IR scalar: linear, cosine, positive quadratic potentials",
                    "verification/nvg_unified_gravity_bridge_audit.py:1219": "that scalar is stated to be external and not derived from W0"}}
Path("b_summary.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out["declared_rule_w_gt_1_fixes_task_K"], indent=1)); print(len(single), len(switch))
for s in switch:
    if s["w_contraction"] == 10.0: print(s)
