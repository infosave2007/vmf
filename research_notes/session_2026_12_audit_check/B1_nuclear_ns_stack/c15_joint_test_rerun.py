#!/usr/bin/env python3
"""Re-run the repo's pre-registered joint held-out test on the Bridge8 winner (L=60, J=31) in-process.
Uses the repo producer (nvg_heldout_joint_likelihood_audit.evaluate_table) and the session helper c1_bridge8_heldout.
Nothing is written to tracked files."""
import json, os, sys, time
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research_notes", "session_2026_12_baby_universes", "inventory"))
sys.path.insert(0, os.path.join(ROOT, "verification"))
import c1_bridge8_heldout as C
import nvg_unified_calibration_envelope_probe as b6
import nvg_heldout_joint_likelihood_audit as HL
t = time.time()
p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
tab = C.beta_table(p); nuc = C.nuclear_terms(p); Sg, Vg = C.snm_fields(p, HL.N_GRID)
ev = HL.evaluate_table(tab["n_fm3"], tab["eps"], tab["P"], S2_0p10=nuc["S2_0p10_numeric"], EPNM_0p10=nuc["EPNM_0p10"],
                       fields=(HL.N_GRID, Sg, Vg), n0_fm3=p.n0_fm3, rotation=True, ground_state_valid=None,
                       vacuum_ok=True, vacuum_applicable=True, label="Bridge8_L60_J31")
row = {"summary": HL.summary_row("Bridge8_L60_J31", ev), "S2_0p10": nuc["S2_0p10_numeric"], "EPNM_0p10": nuc["EPNM_0p10"], "wall_s": time.time() - t}
json.dump(row, open(os.path.join(HERE, "c15_joint_test_rerun.json"), "w"), indent=1, default=str)
print(json.dumps(row, indent=1, default=str)[:3000])
