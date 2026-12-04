import sys, json, time
sys.path.insert(0, '/home/user/vmf/research_notes/session_2026_12_baby_universes/inventory')
sys.path.insert(0, '/home/user/vmf/verification')
import c1_bridge8_heldout as C
import nvg_unified_calibration_envelope_probe as b6
import nvg_heldout_joint_likelihood_audit as HL
out = 'research_notes/session_2026_12_review_bridge8_soft/scan.json'
res = []
grid = [(60, 31.0), (48, 31.5)] + [(L, J) for J in (31.0, 31.5, 32.0) for L in (40, 44, 48, 52, 56, 60) if (L, J) not in ((60, 31.0), (48, 31.5))]
for L, J in grid:
    t = time.time()
    b6.FIXED_J_MEV = J
    try:
        p = b6.calibrate_envelope_point(0.16, 0.62, float(L), zeta_rmf=0.0165)
        tab = C.beta_table(p)
        nuc = C.nuclear_terms(p)
        Sg, Vg = C.snm_fields(p, HL.N_GRID)
        ev = HL.evaluate_table(tab["n_fm3"], tab["eps"], tab["P"], S2_0p10=nuc["S2_0p10_numeric"], EPNM_0p10=nuc["EPNM_0p10"],
                               fields=(HL.N_GRID, Sg, Vg), n0_fm3=p.n0_fm3, rotation=True, ground_state_valid=None,
                               vacuum_ok=True, vacuum_applicable=True, label=f"L{L}_J{J}")
        row = {"L": L, "J": J, "summary": HL.summary_row(f"L{L}_J{J}", ev), "S2_0p10": nuc["S2_0p10_numeric"], "EPNM_0p10": nuc["EPNM_0p10"], "s": round(time.time()-t, 1)}
    except Exception as e:
        row = {"L": L, "J": J, "error": repr(e)}
    res.append(row); json.dump(res, open(out, 'w'), indent=1, default=str)
    print(json.dumps(row, default=str)[:600], flush=True)
