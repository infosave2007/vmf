#!/usr/bin/env python3
"""B6 6.2: is the f126 'Born rule relaxation' circular?  The generator is built from p_eq (script lines 63-94),
and p_eq = |psi|^2 (line 182-184).  Test: feed the SAME repo generator/integrator with targets that are NOT |psi|^2.
If the flow relaxes equally well to any positive target, it carries no information about the Born rule.
Read-only import of repo functions (python -B), main() never called."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_frontier126_math_2d_born_rule_double_slit_vortex_relaxation_audit as f126

n_xy = 41
x1d = np.linspace(-4.0, 4.0, n_xy); dx = float(x1d[1] - x1d[0]); area = dx * dx
X, Y = np.meshgrid(x1d, x1d, indexing="ij")
sig_s, k0 = 1.15, 2.6
psi = (np.exp(-((X - 1.1) ** 2 + Y ** 2) / (2 * sig_s ** 2) + 1j * k0 * X) + np.exp(-((X + 1.1) ** 2 + Y ** 2) / (2 * sig_s ** 2) - 1j * k0 * X)) * ((X - 0.15) + 1j * (Y - 0.15) + 0.25)
def norm(p):
    p = p + 1.0e-6 * float(np.max(p))
    return p / (float(np.sum(p)) * area)
rng = np.random.default_rng(7)
targets = {
    "born_|psi|^2 (script)": norm(np.abs(psi) ** 2),
    "non_born_|psi|^1": norm(np.abs(psi)),
    "non_born_|psi|^4": norm(np.abs(psi) ** 4),
    "non_born_|Re psi|^2": norm(np.real(psi) ** 2),
    "arbitrary_checkerboard": norm(1.0 + 0.9 * np.sign(np.sin(2.0 * X) * np.sin(2.0 * Y)) + 0.0 * X),
    "arbitrary_random_lognormal": norm(np.exp(rng.normal(0, 1.0, size=X.shape))),
}
rho0 = np.exp(-((X - 1.4) ** 2 + (Y + 1.2) ** 2) / (2 * 0.85 ** 2)) + 1.0e-6
rho0 /= float(np.sum(rho0)) * area
p_born = targets["born_|psi|^2 (script)"]
out = {}
for name, p in targets.items():
    r = f126._integrate_2d_flow(p, rho0, dx, diff_d=1.0, dt=0.125, n_steps=120)
    rf = r["rho_final"].ravel()
    out[name] = {"F0": r["F0"], "F_final": r["F_final"], "L1_final": r["L1_final"], "corr_with_own_target_0": r["corr_0"],
                 "corr_with_own_target_final": r["corr_final"], "corr_with_born_final": float(np.corrcoef(rf, p_born.ravel())[0, 1]),
                 "monotone_kl": r["monotone_kl"], "mass_err_max": r["mass_err_max"]}
# generator property: G @ p_eq == 0 for the target put in by hand (stationarity is by construction)
G = f126._build_detailed_balance_2d_generator(p_born, dx, 1.0)
out["max_abs_G_times_p_eq"] = float(np.max(np.abs(G @ p_born.ravel())))
out["max_abs_column_sum_G"] = float(np.max(np.abs(np.asarray(G.sum(axis=0)).ravel())))
# does the Schrodinger phase / current enter anywhere?  same |psi|^2 with phase removed -> identical generator
G2 = f126._build_detailed_balance_2d_generator(norm(np.abs(np.abs(psi)) ** 2), dx, 1.0)
out["generator_identical_if_phase_of_psi_removed"] = bool(abs(G - G2).max() == 0.0)
Path(__file__).with_name("m3_f126_circularity.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
