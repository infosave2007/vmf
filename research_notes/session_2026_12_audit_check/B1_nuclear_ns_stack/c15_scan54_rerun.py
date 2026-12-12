#!/usr/bin/env python3
"""Re-run the Bridge-8 54-point Stage-A scan in-process with repo functions (nothing written to tracked files).
Counts how many grid points fail as shipped (EOM convergence error) and need the retry wrapper."""
import json, os, sys, time
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification")))
import nvg_two_condensate_unified_audit as law2
import nvg_unified_primary_gate_pairing_bridge as b8
_orig = law2.solve_beta_point
state = {"retries": 0}
def _safe(pp, nf, guess=None):
    try:
        return _orig(pp, nf, guess)
    except law2.AuditError:
        state["retries"] += 1
        return _orig(pp, nf, None)
rows = []; t0 = time.time(); shipped_fail = 0
for zeta in b8.SCAN_ZETA_GRID:
    for n0 in b8.SCAN_N0_GRID:
        for y in b8.SCAN_YSTAR_GRID:
            for L in b8.SCAN_L_GRID:
                law2.solve_beta_point = _orig
                try:
                    r = b8.evaluate_widened_stage_a_point(n0, y, L, zeta); shipped = True
                except Exception as e:
                    shipped = False; shipped_fail += 1
                    law2.solve_beta_point = _safe
                    try:
                        r = b8.evaluate_widened_stage_a_point(n0, y, L, zeta)
                    except Exception as e2:
                        r = {"zeta_RMF": zeta, "n0_fm3": n0, "M_eff_over_M_N": y, "L_MeV": L, "error": repr(e2)}
                r = {k: v for k, v in r.items() if k != "frozen_params"}; r["ran_as_shipped"] = shipped
                rows.append(r)
                json.dump({"rows": rows, "elapsed_s": time.time() - t0, "shipped_fail": shipped_fail}, open(os.path.join(HERE, "c15_scan54_rerun.json"), "w"), indent=1, default=float)
ok = [r for r in rows if "error" not in r]
surv = [r for r in ok if r["passes_primary_gate"]]
win = min(surv, key=lambda r: (r["abs_j_eff_diff_MeV"], -r["M_max_Msun"])) if surv else None
summ = {"n_points": len(rows), "n_ok": len(ok), "n_failed_as_shipped": shipped_fail, "n_survivors": len(surv),
        "all_bounded": all(r["global_stability_pass"] for r in ok), "all_causal": all(r["causality_pass"] for r in ok),
        "winner": win, "survivors": [(r["zeta_RMF"], r["n0_fm3"], r["M_eff_over_M_N"], r["L_MeV"], r["M_max_Msun"], r["Lambda_1_4"], r["R_1_4_km"]) for r in surv],
        "Lambda_1_4_range_survivors": [min(r["Lambda_1_4"] for r in surv), max(r["Lambda_1_4"] for r in surv)] if surv else None,
        "Mmax_range_survivors": [min(r["M_max_Msun"] for r in surv), max(r["M_max_Msun"] for r in surv)] if surv else None}
json.dump({"rows": rows, "summary": summ, "elapsed_s": time.time() - t0}, open(os.path.join(HERE, "c15_scan54_rerun.json"), "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
