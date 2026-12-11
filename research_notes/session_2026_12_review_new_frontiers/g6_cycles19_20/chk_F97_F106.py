"""Independent checks of F97 (c172 selection) and F106 (Slater exchange 'zero-parameter').
Runs against the scratch copy vcopy/ so nothing in verification/ is written."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / "vcopy"))
import nvg_frontier97_she_beta4_n172_subshell_diagnosis_audit as f97
import nvg_frontier106_she_rmf_coulomb_exchange_z119_120_5reactions_audit as f106
import nvg_frontier93_z119_riken_and_she_z112_118_calibration_audit as f93

# 1) F97: is the "held-out" N>=175 set really held out? best model chosen by RMS_all18
print("F97 scan (selection key = RMS_all18 includes N>=175):")
for c in (3.6, 2.5, 1.5, 1.0, 0.5, 0.25, 0.0):
    r = f97._eval_18_nuclei(c, 0.0)
    print(f"  c172={c:4.2f} RMS18={r['RMS_all18_MeV']:.3f} train(N<=174)={r['RMS_train_N_le_174_MeV']:.3f} "
          f"test(N>=175)={r['RMS_heldout_N_ge_175_MeV']:.3f} bias={r['bias_all18_MeV']:+.3f}")
# what would a train-only selection give?
best_train = min((f97._eval_18_nuclei(c, 0.0) for c in np.arange(0, 4.01, 0.25)), key=lambda r: r["RMS_train_N_le_174_MeV"])
print("  train-only choice c172=", best_train["c172_MeV"], "test RMS=", round(best_train["RMS_heldout_N_ge_175_MeV"], 3))

# 2) F106: c_ex value and dependence on r0
e2 = f106.ALPHA_HBARC_MEV_FM
pref = 0.75 * (9.0 / (4.0 * math.pi ** 2)) ** (1.0 / 3.0)
r0_ms = 0.6 * e2 / 0.7053  # r0 implied by the direct-Coulomb coefficient 0.7053 already in the LDM
print("\nF106: c_ex(r0=1.1428 from n0=0.16) =", round(pref * e2 / f106.R0_B5_FM, 4),
      "; r0 implied by LDM direct Coulomb 0.7053 =", round(r0_ms, 4), "-> consistent c_ex =", round(pref * e2 / r0_ms, 4))
for c_ex in (0.0, 0.3, 0.45, pref * e2 / r0_ms, 0.55, f106.C_EX_RMF_SLATER_MEV, 0.6, 0.7, 0.8):
    r = f106._eval_18_with_slater(0.5, c_ex)
    print(f"  c_ex={c_ex:.4f} RMS18={r['RMS_all18_MeV']:.4f} bias={r['bias_all18_MeV']:+.4f} test={r['RMS_heldout_N_ge_175_MeV']:.4f}")
# best-fit c_ex (1-parameter fit to all 18)
grid = np.linspace(0.0, 1.0, 1001)
rms = [f106._eval_18_with_slater(0.5, c)["RMS_all18_MeV"] for c in grid]
print("  best-fit c_ex on all 18 =", round(float(grid[int(np.argmin(rms))]), 4), "RMS=", round(min(rms), 4))
# joint (c172, c_ex) best fit
best = None
for c172 in np.arange(0.0, 3.61, 0.25):
    for c in np.linspace(0.3, 0.9, 61):
        v = f106._eval_18_with_slater(float(c172), float(c))["RMS_all18_MeV"]
        if best is None or v < best[0]:
            best = (v, c172, c)
print("  joint best (RMS, c172, c_ex):", tuple(round(x, 4) for x in best))
# Slater dQ_alpha contribution for 294Og
z, a = 118, 294
dq = (-pref * e2 / f106.R0_B5_FM) * (z ** (4 / 3) / a ** (1 / 3) - (z - 2) ** (4 / 3) / (a - 4) ** (1 / 3))
print("  Slater shift of Q_alpha(294Og) =", round(dq, 4), "MeV")
