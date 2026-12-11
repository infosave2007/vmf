#!/usr/bin/env python3
"""Collect T4 results into t4_results.json with the verdict against declared.json."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / "t4_results_main.json").read_text())
L = json.loads((HERE / "t4_results_loops.json").read_text())
C = json.loads((HERE / "t4_results_r3c.json").read_text())
decl = (HERE / "declared.json").read_bytes()

KEYS = ("status", "M_max", "R_eq_144", "chi2", "p_chi2_nu", "max_abs_z_PIT", "z_PIT", "passes_S", "split_16O_1p", "passes_O")


def row(j):
    r = {k: j.get(k) for k in KEYS}
    r["G"] = (j.get("ground_state") or {}).get("valid")
    r["converges"] = (j.get("joint_verdict") or {}).get("converges")
    return r


def dsel(d, xs=("2.0", "2.8", "4.0")):
    return {x: round(d[x]["D_percent"], 4) for x in xs}


r0n = M["joint"]["R0"]["nuclear"]
r0_nuc_chi2 = (r0n["S2_0p10"] - 25.5) ** 2 + (r0n["EPNM_0p10"] - 11.4) ** 2
out = {
    "task": "T4_omega",
    "declared_sha256": hashlib.sha256(decl).hexdigest(),
    "verdict": "FAIL",
    "verdict_reason": ("No counted reading (R0, R2, R3) gives PASS_dip or PASS_joint. R2 and R3 weaken the coupling by 0.07-0.30 % "
                       "and 0.004-0.16 % at 2-4 n0 (target envelope 0.38-1.13 / 0.58-1.74 / 0.36-1.09 % at 2 / 2.8 / 4 n0); "
                       "R0 strengthens it at 2-3 n0 and does not bind nuclear matter. Joint test: R2 chi2 12.35, R3 chi2 12.31 "
                       "(both max|z| 2.14-2.15, S fails), R0 no stellar branch (crust match impossible, E/A = +124 MeV)."),
    "dip_coupling_level_percent": {
        "target_envelope": {"2.0": [0.378, 1.133], "2.8": [0.581, 1.742], "4.0": [0.364, 1.092]},
        "R0_bare_action": dsel(M["dip_curves_snm"]["R0"]),
        "R2_two_condensate": dsel(M["dip_curves_snm"]["R2"]),
        "R3_full_W_equation": dsel(M["dip_curves_snm"]["R3"]),
        "R1_island_y0.84 (reported)": dsel(M["dip_R1_forward_chain"]["NVG_island_y0.84_a5min"]),
        "R1_quartic_y0.87 (reported)": dsel(M["dip_R1_forward_chain"]["NVG_quartic_y0.87"]),
        "R3C_Chin_RHA (sensitivity, not derivable)": dsel(C["dip_snm"]),
        "full_curves": {"R0": M["dip_curves_snm"]["R0"], "R2": M["dip_curves_snm"]["R2"], "R3": M["dip_curves_snm"]["R3"], "R3C": C["dip_snm"]},
        "note": "D = 1 - y(n0)/y(n) is the coupling-level dip (g_eff = g/y). The vector STRENGTH (g/m_A)^2 changes by about 2 D. "
                "Round 3 quoted the R2 strength softening (0.14 / 0.59 % at 2 / 4 n0) next to the coupling-level dip 0.6-1.7 %; "
                "at equal footing the R2 dip is 0.07 / 0.15 / 0.30 % at 2 / 2.8 / 4 n0, i.e. 4-12x below the target at 2.8 n0.",
    },
    "dip_criterion": dict(M["dip_criterion"], R3C_sensitivity=C["dip_criterion"]),
    "beta_pressure_change_percent_vs_TW99": {
        k: {x: round(v[x]["dP_rel_percent"], 3) for x in v} for k, v in M["beta_pressure_vs_host"].items()},
    "beta_pressure_change_R3C_percent": {x: round(v, 3) for x, v in C["beta_pressure_vs_host"].items()},
    "joint_test": {
        "TW99_host (validation, ref chi2 11.149989)": row(M["joint"]["TW99_host_validation"]),
        "TGT_a-0.04 (round-3 hand-inserted dip, validation, ref chi2 7.53)": row(M["joint"]["TGT_a-0.04"]),
        "R2": row(M["joint"]["R2"]),
        "R3": row(M["joint"]["R3"]),
        "R0": {"status": M["joint"]["R0"]["status"], "nuclear": r0n, "chi2_terms_7_8_only": r0_nuc_chi2,
               "z_S2": r0n["S2_0p10"] - 25.5, "z_EPNM": r0n["EPNM_0p10"] - 11.4,
               "reading": "pre-registration: crust-match failure -> likelihood zero; the two nuclear terms alone give chi2 = %.0f" % r0_nuc_chi2},
        "R1_island_y0.84 (reported)": row(M["joint"]["R1_NVG_island_y0.84_a5min"]),
        "R1_quartic_y0.87 (reported)": row(M["joint"]["R1_NVG_quartic_y0.87"]),
        "R3C_Chin_RHA (sensitivity, not derivable)": row(C["joint"]),
    },
    "PASS_joint": {"R0": False, "R2": M["joint"]["R2"]["passes_S"], "R3": M["joint"]["R3"]["passes_S"]},
    "saturation": {"R2": M["joint"]["R2"]["saturation"], "R3": M["joint"]["R3"]["saturation"], "R3C": C["joint"]["saturation"],
                   "TW99": M["joint"]["TW99_host_validation"]["saturation"]},
    "mixing_tree_level": {
        "identity": "R2: W^2 = W0^2 + q_phi^2 A0^2 / lambda exactly; eliminating W gives L_eff = m_omega^2 A0^2/2 + q_phi^4 A0^4 /(4 lambda)",
        "zeta_eq": L["zeta_eq"],
        "reading": "the induced omega^4 coupling is 44-475x below the zeta of FSUGold (0.06) / Bridge8 (0.0165); at the mean-field "
                   "level the mixing is exactly the R2/R3 W response already in the EOS; at rest (k = 0) A0 is not a propagating "
                   "mode, so the mixing does not shift the omega pole (argument, not computed)",
    },
    "loops": {
        "kappa_over_Lambda4": {"A": L["kappa_A_over_Lambda4"], "N": L["kappa_N_over_Lambda4"]},
        "max_abs_shift_of_D_percent": {k: max(abs(v) for kk, vv in L["dips"][k].items() if kk != "tree"
                                               for v in vv.get("shift_of_D_vs_tree_percent", {}).values()
                                               ) for k in ("R0", "R2")},
        "R3_onshell_shift": L["dips"]["R3"]["A+W+N_Wdir (on-shell)"]["shift_of_D_vs_tree_percent"],
        "R3_Chin_RHA_shift (not derivable)": L["dips"]["R3"]["Chin_RHA_Wsource (sensitivity, NOT derivable)"]["shift_of_D_vs_tree_percent"],
        "in_medium_W_loop_remainder_over_vector_energy": {x: v["ratio"] for x, v in L["in_medium_W_loop_remainder"].items()},
        "R3_W_sources_at_n0_MeV4": L["R3_sources_at_n0_MeV4"],
        "reading": "loops fixed by the on-shell vacuum conditions shift D by <= 1.1e-4 percent; the only sizeable loop (nucleon "
                   "Dirac sea with M* = M y - Phi on the TW99 host) needs counterterms (Phi y, Phi^2, ...) that the action lacks, so "
                   "it is not derivable; in Chin's scheme it adds 0.2-0.6 percent to D and still fails both criteria",
    },
    "theorem_stationary_condensate": {
        "statement": "eps = eps_host(n) + S(n)(y-1) + K (y-1)^2 / 2, y stationary -> Delta eps = -S^2/(2K), Delta P = -(S/K)(n S' - S/2) "
                     "(leading order). For the pure vector source (R2) S = -C n^2 and Delta P < 0 at every density whenever "
                     "d ln(C n^2)/d ln n > 1/2 (TW99: 1.6-1.8). The target needs Delta P < 0 at 1.5-2 n0 AND > 0 at 4 n0; with the "
                     "scalar source (R3) S changes sign between 2 and 3 n0, which gives the opposite pattern (+ below, - above).",
        "numbers_percent": {"needed_TGT_a-0.04": M["beta_pressure_vs_host"]["TGT_a-0.04"], "R2": M["beta_pressure_vs_host"]["R2"],
                            "R3": M["beta_pressure_vs_host"]["R3"]},
    },
    "validation": {"thermo_check_max_rel": M["thermo_check_max_rel"], "R3C_thermo": C["thermo_check_max_rel"],
                   "host_chi2_reproduced": M["joint"]["TW99_host_validation"]["chi2"], "target_chi2_reproduced": M["joint"]["TGT_a-0.04"]["chi2"],
                   "R2_vs_round3_chi2_12.349": M["joint"]["R2"]["chi2"]},
    "files": ["declared.json", "t4_core.py", "run_t4.py", "t4_loops.py", "run_r3c.py", "t4_collect.py", "t4_results_main.json",
              "t4_results_loops.json", "t4_results_r3c.json", "t4_results.json", "run_t4.log"],
}
(HERE / "t4_results.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: out[k] for k in ("verdict", "dip_coupling_level_percent", "PASS_joint", "beta_pressure_change_percent_vs_TW99", "loops")}, indent=1, default=str)[:5000])
