#!/usr/bin/env python3
"""Check 5.1: Z=120 mass model in f10/f20/f97/f106. Read-only wrt repo; writes c51_z120.json here."""
import json, math, sys, os
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
VER = HERE.parents[2] / "verification"
sys.path.insert(0, str(VER))
import numpy as np
import nvg_frontier10_deformed_superheavy_fission as f10
import nvg_frontier20_z120_synthesis_cross_sections as f20
import nvg_frontier87_z120_berkeley_dubna_blind_chains_audit as f87
import nvg_frontier93_z119_riken_and_she_z112_118_calibration_audit as f93
import nvg_frontier97_she_beta4_n172_subshell_diagnosis_audit as f97
import nvg_frontier106_she_rmf_coulomb_exchange_z119_120_5reactions_audit as f106

out = {}
T = f93.NNDC_18_TRANSITIONS
DMA = 2.424915

# ---------- own independent re-implementation (no call into f97/f20 mass functions) ----------
def ld_def(Z, A, b2):
    asym = (A - 2.0 * Z) / A
    a_s = 17.94 * (1 - 1.78 * asym**2)
    es0 = a_s * A ** (2 / 3); ec0 = 0.7053 * Z**2 / A ** (1 / 3)
    bs = 1 + 0.4 * b2**2 - 0.14 * b2**3 + 0.08 * b2**4
    bc = 1 - 0.2 * b2**2 + 0.08 * b2**3 - 0.06 * b2**4
    e = es0 * (bs - 1) + ec0 * (bc - 1)
    if b2 > 0.45:
        x = (Z**2 / A) / 48.8
        e -= 9.5 * max(0.0, x - 0.72) * ((b2 - 0.45) ** 2.2) * A ** (2 / 3) * 0.25
    return e

def shell(Z, N, b2, c172):
    g = lambda x: math.exp(-x * x)
    sph = (-3.8 * g((Z - 120) / 2.2) - 2.4 * g((Z - 114) / 2.0) - 4.2 * g((N - 184) / 4.2) - c172 * g((N - 172) / 3.2))
    pocket = -4.8 * g((Z - 110) / 5.5) * g((N - 168) / 7.5)
    return sph * g(b2 / 0.16) + pocket * g((b2 - 0.22) / 0.11) - 1.1 * g((Z - 120) / 4.0) * g((b2 + 0.16) / 0.10)

B2 = np.linspace(-0.24, 0.34, 59)
def mass(Z, N, c172, include_ld, c_ex=0.0):
    A = Z + N; asym = (A - 2.0 * Z) / A
    ev = -15.68 * A * (1 - 1.85 * asym**2); es = 17.94 * A ** (2 / 3) * (1 - 1.78 * asym**2)
    ec = 0.7053 * Z**2 / A ** (1 / 3) - 0.78 * Z**2 / A
    ee = Z % 2 == 0 and N % 2 == 0; oo = Z % 2 == 1 and N % 2 == 1
    ep = -11.5 / math.sqrt(A) if ee else (11.5 / math.sqrt(A) if oo else 0.0)
    best = min(((ld_def(Z, A, float(b)) + shell(Z, N, float(b), c172), float(b)) for b in B2), key=lambda t: t[0])
    b2 = best[1]
    btot = ev + es + ec + ep + shell(Z, N, b2, c172) + (ld_def(Z, A, b2) if include_ld else 0.0)
    return Z * 7.28897 + N * 8.07132 + btot - c_ex * Z ** (4 / 3) / A ** (1 / 3), b2

def stats(c172, include_ld, c_ex=0.0):
    r = []; tr = []; te = []; rows = []
    for name, Z, N, q in T:
        mp, b2p = mass(Z, N, c172, include_ld, c_ex); md, b2d = mass(Z - 2, N - 2, c172, include_ld, c_ex)
        d = mp - md - DMA - q; r.append(d); (tr if N <= 174 else te).append(d)
        rows.append((name, round(d, 3), round(b2p, 2), round(b2d, 2)))
    r = np.array(r); rms = lambda a: float(np.sqrt(np.mean(np.array(a) ** 2)))
    return {"c172": c172, "include_ld": include_ld, "c_ex": c_ex, "RMS_all": rms(r), "MAE": float(np.mean(abs(r))), "bias": float(r.mean()),
            "scatter": float(r.std()), "RMS_train_N_le_174": rms(tr), "RMS_heldout_N_ge_175": rms(te), "rows": rows}

# A. reproduce the paper table (LD def energy omitted as in repo, no beta4) with own code
own = {str(c): stats(c, False) for c in (3.6, 1.5, 0.5, 0.0)}
out["A_own_reimpl_repo_convention_noLD"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in own.items()}
# cross-check with repo functions
rep = {str(c): f97._eval_18_nuclei(c, 0.0) for c in (3.6, 1.5, 0.5, 0.0)}
out["A_repo_f97_function"] = {k: {kk: v[kk] for kk in ("RMS_all18_MeV", "bias_all18_MeV", "RMS_train_N_le_174_MeV", "RMS_heldout_N_ge_175_MeV", "scatter_around_bias_RMS_MeV")} for k, v in rep.items()}
rep_b4 = {str(c): f97._eval_18_nuclei(c, 1.0) for c in (0.5, 0.0)}
out["A_repo_f97_function_beta4"] = {k: {kk: v[kk] for kk in ("RMS_all18_MeV", "bias_all18_MeV", "RMS_train_N_le_174_MeV", "RMS_heldout_N_ge_175_MeV")} for k, v in rep_b4.items()}

# B. is c172 selected on data? continuous scan, three selection criteria
grid = np.round(np.arange(0.0, 4.01, 0.1), 2)
sc = [stats(float(c), False) for c in grid]
out["B_c172_scan_noLD"] = {
    "argmin_RMS_all18": min(sc, key=lambda s: s["RMS_all"])["c172"], "min_RMS_all18": min(s["RMS_all"] for s in sc),
    "argmin_RMS_train_only": min(sc, key=lambda s: s["RMS_train_N_le_174"])["c172"], "min_RMS_train": min(s["RMS_train_N_le_174"] for s in sc),
    "argmin_RMS_heldout": min(sc, key=lambda s: s["RMS_heldout_N_ge_175"])["c172"],
    "table": [(s["c172"], round(s["RMS_all"], 3), round(s["RMS_train_N_le_174"], 3), round(s["RMS_heldout_N_ge_175"], 3)) for s in sc[::5]],
    "four_point_grid_in_repo": {k: (round(v["RMS_all"], 3), round(v["RMS_train_N_le_174"], 3), round(v["RMS_heldout_N_ge_175"], 3)) for k, v in own.items()},
}

# C. liquid-drop deformation energy dropped at line 133 when beta4_scale == 0: effect of restoring it
own_ld = {str(c): stats(c, True) for c in (3.6, 1.5, 0.5, 0.0)}
out["C_with_LD_def_energy_restored"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in own_ld.items()}
sc_ld = [stats(float(c), True) for c in grid]
out["C_c172_scan_withLD"] = {"argmin_RMS_all18": min(sc_ld, key=lambda s: s["RMS_all"])["c172"], "min_RMS_all18": min(s["RMS_all"] for s in sc_ld),
                             "argmin_RMS_train_only": min(sc_ld, key=lambda s: s["RMS_train_N_le_174"])["c172"]}
# size of dropped term for a few nuclei
ex = []
for name, Z, N, q in T[:18]:
    mp, b2p = mass(Z, N, 0.5, False); md, b2d = mass(Z - 2, N - 2, 0.5, False)
    ex.append((name, b2p, round(ld_def(Z, Z + N, b2p), 3), b2d, round(ld_def(Z - 2, Z + N - 4, b2d), 3)))
out["C_dropped_LD_term_parent_daughter_MeV_c172_0p5"] = ex
# f20 has the same omission? compare f20 mass vs own noLD at c172=3.6 (f10 shell has extra SD term + wider b2 grid)
out["C_f20_vs_own_noLD_c3p6_294Og"] = {"f20": f20._mass_excess_she(118, 176), "own_noLD": mass(118, 176, 3.6, False)[0], "own_withLD": mass(118, 176, 3.6, True)[0]}

# D. Slater term (f106): reproduce, then with LD restored
cex = f106.C_EX_RMF_SLATER_MEV
out["D_slater"] = {"c_ex": cex, "repo_f106": {k: v for k, v in f106._eval_18_with_slater(0.5, cex).items() if k != "rows"},
                   "own_noLD": {k: v for k, v in stats(0.5, False, cex).items() if k != "rows"},
                   "own_withLD": {k: v for k, v in stats(0.5, True, cex).items() if k != "rows"},
                   "own_noLD_c172_3p6_slater": {k: v for k, v in stats(3.6, False, cex).items() if k != "rows"}}
sl = [stats(float(c), False, cex) for c in grid]
out["D_slater"]["argmin_c172_with_slater_RMS_all"] = min(sl, key=lambda s: s["RMS_all"])["c172"]
out["D_slater"]["294Og_resid_noLD"] = [r for r in stats(0.5, False, cex)["rows"] if r[0] == "294Og"]

# E. Does RMF enter? f10 reads f2 JSON (spherical RMF Q_alpha) only in build_result(); f20 mass does not.
src = {n: (VER / n).read_text() for n in ("nvg_frontier10_deformed_superheavy_fission.py", "nvg_frontier20_z120_synthesis_cross_sections.py",
       "nvg_frontier97_she_beta4_n172_subshell_diagnosis_audit.py", "nvg_frontier106_she_rmf_coulomb_exchange_z119_120_5reactions_audit.py",
       "nvg_frontier87_z120_berkeley_dubna_blind_chains_audit.py", "nvg_frontier93_z119_riken_and_she_z112_118_calibration_audit.py")}
out["E_token_counts"] = {n: {t: s.count(t) for t in ("W0", "859", "dirac_hartree", "nvg_unified", "eigh", "F2_RESULTS_PATH", "math.exp(-")} for n, s in src.items()}
(HERE / "c51_z120.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
