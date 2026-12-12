#!/usr/bin/env python3
"""Claim 1.4: re-run repo functions in-process (no --write, nothing saved to tracked files)."""
import json, math, os, sys, time
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification")))
import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6
import nvg_unified_primary_gate_pairing_bridge as b8
import nvg_unified_ns_microphysics_bridge as b9a
import nvg_unified_thermal_response_bridge as b5
import nvg_thermal_master_response as tmr

OUT = {}
p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
t0 = time.time()
cc = b9a.find_core_crust_transition(p)
OUT["core_crust_repo"] = cc; OUT["t_core_crust_s"] = time.time() - t0
print("core-crust", json.dumps(cc, default=float))
kc = b9a.uniform_kelvin_cowling_control(compactness=1e-4, ell=2)
OUT["kelvin_control_C1e-4"] = kc
# is the 5.7e-5 a numerical error or the physical O(C) relativistic correction? scan compactness
scan = {}
for C in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
    try:
        k = b9a.uniform_kelvin_cowling_control(compactness=C, ell=2)
        scan[str(C)] = {"rel_err": k.get("rel_err", abs(k["omega_ratio"] - 1)), "ratio": k["omega_ratio"]}
    except Exception as e:
        scan[str(C)] = repr(e)
OUT["kelvin_control_compactness_scan"] = scan
print("kelvin", json.dumps(kc, default=float)); print(json.dumps(scan, default=float))
t0 = time.time()
try:
    sc = b8._solve_stage_c_cross_bridge(p)
    OUT["stage_c_runs_as_shipped"] = True
except Exception as e:
    OUT["stage_c_runs_as_shipped"] = False
    OUT["stage_c_error_as_shipped"] = repr(e)
    print("STAGE C AS SHIPPED FAILED:", repr(e))
    # in-process retry wrapper (same idea as b9a._safe_solve_beta); no repo file is changed
    _orig = law2.solve_beta_point
    def _safe(pp, nf, guess=None):
        try:
            return _orig(pp, nf, guess)
        except law2.AuditError:
            return _orig(pp, nf, None)
    law2.solve_beta_point = _safe
    sc = b8._solve_stage_c_cross_bridge(p)
OUT["stage_c_repo"] = sc; OUT["t_stage_c_s"] = time.time() - t0
print("stage C", time.time() - t0, json.dumps(sc["thermal_response_T70_mu875"], default=float))
for s in sc["hartle_iloveq_stars"]:
    print({k: s[k] for k in s if not isinstance(s[k], (list, dict))})
# Ward identity vs quadrature order (is the check sensitive to numerics?)
p_b5 = b8._to_b5_params(p)
st = b5.solve_gc_for_asymmetry(p_b5, 70.0, 875.0, 0.0, k_grid=b5._gl_grid())
ward = {}
for po, uo in ((24, 24), (40, 24), (80, 60), (160, 120), (300, 200)):
    r = b5._finite_q_master_5x5(p_b5, st, 100.0, 1j * 70.0, p_order=po, u_order=uo)
    ward[f"{po}x{uo}"] = {"ward": r["ward_max_rel_err"], "ph_only": r["ph_only_negative_control_ward_rel_err"],
                          "vv_real": r["K_6comp"]["vv"]["real"], "vL_imag": r["K_6comp"]["vL"]["imag"], "LL_real": r["K_6comp"]["LL"]["real"]}
OUT["ward_vs_quadrature_order"] = ward
print(json.dumps(ward, indent=0))
ward2 = {}
for (q, z) in ((100.0, 1j * 70.0), (100.0, 5j), (300.0, 1j * 2 * math.pi * 70.0), (20.0, 200j), (100.0, 50 + 30j)):
    try:
        r = b5._finite_q_master_5x5(p_b5, st, q, z)
        ward2[f"q={q},z={z}"] = {"ward": r["ward_max_rel_err"], "direct_vs_schur": r["direct_vs_schur_rel_err"]}
    except Exception as e:
        ward2[f"q={q},z={z}"] = repr(e)
OUT["ward_other_points"] = ward2
print(json.dumps(ward2, indent=0))
json.dump(OUT, open(os.path.join(HERE, "c14_repo_reruns.json"), "w"), indent=1, default=float)
