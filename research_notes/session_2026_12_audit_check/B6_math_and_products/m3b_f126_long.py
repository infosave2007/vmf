#!/usr/bin/env python3
"""B6 6.2 addendum: longer integration (T=120) for non-Born targets with the repo integrator (read-only import)."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_frontier126_math_2d_born_rule_double_slit_vortex_relaxation_audit as f126
x1d = np.linspace(-4.0, 4.0, 41); dx = float(x1d[1] - x1d[0]); area = dx * dx
X, Y = np.meshgrid(x1d, x1d, indexing="ij")
psi = (np.exp(-((X - 1.1) ** 2 + Y ** 2) / (2 * 1.15 ** 2) + 2.6j * X) + np.exp(-((X + 1.1) ** 2 + Y ** 2) / (2 * 1.15 ** 2) - 2.6j * X)) * ((X - 0.15) + 1j * (Y - 0.15) + 0.25)
def norm(p):
    p = p + 1.0e-6 * float(np.max(p)); return p / (float(np.sum(p)) * area)
rng = np.random.default_rng(7)
T = {"born_|psi|^2": norm(np.abs(psi) ** 2), "non_born_|psi|^4": norm(np.abs(psi) ** 4), "non_born_|Re psi|^2": norm(np.real(psi) ** 2),
     "arbitrary_checkerboard": norm(1.0 + 0.9 * np.sign(np.sin(2.0 * X) * np.sin(2.0 * Y))), "arbitrary_random_lognormal": norm(np.exp(rng.normal(0, 1.0, size=X.shape)))}
rho0 = np.exp(-((X - 1.4) ** 2 + (Y + 1.2) ** 2) / (2 * 0.85 ** 2)) + 1.0e-6; rho0 /= float(np.sum(rho0)) * area
out = {}
for k, p in T.items():
    r = f126._integrate_2d_flow(p, rho0, dx, diff_d=1.0, dt=0.125, n_steps=960)
    out[k] = {"T": 120.0, "F0": r["F0"], "F_final": r["F_final"], "corr_with_own_target_final": r["corr_final"],
              "corr_with_born_final": float(np.corrcoef(r["rho_final"].ravel(), T["born_|psi|^2"].ravel())[0, 1])}
Path(__file__).with_name("m3b_f126_long.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
