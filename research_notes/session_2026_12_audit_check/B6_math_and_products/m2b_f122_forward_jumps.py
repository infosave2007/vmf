#!/usr/bin/env python3
"""B6 6.5 addendum: is the f122 forward map Delta_f(ell) continuous? (integration lower limit r_wall is
snapped to a 200-point grid, script line 80). Read-only import, python -B."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit as f122
m, a, l0 = 4.80, 0.88, f122.ELL_TRUE_KM
ells = np.linspace(l0 * 0.97, l0 * 1.03, 6001)
df = np.array([f122._kerr_hayward_echo_comb_hz(m, a, float(e)) for e in ells])
d = np.diff(df)
med = np.median(d)
jumps = np.where(d > 5 * med)[0]
out = {"ell_range_km": [float(ells[0]), float(ells[-1])], "n_points": len(ells), "median_step_Hz": float(med),
       "n_jumps_gt_5x_median": int(len(jumps)), "monotone_non_decreasing": bool(np.all(d >= 0)),
       "jumps": [{"ell_km": float(ells[i]), "rel_to_true_pct": float((ells[i] / l0 - 1) * 100), "jump_Hz": float(d[i]),
                  "jump_rel_pct_of_df": float(d[i] / df[i] * 100)} for i in jumps[:40]]}
# fraction of total rise carried by jumps
out["frac_of_total_rise_in_jumps"] = float(d[jumps].sum() / (df[-1] - df[0])) if len(jumps) else 0.0
# reconstructed values for 200 seeds: how many land (within 1e-5 rel) on a jump location
seeds = json.loads(Path(__file__).with_name("m2_f122_seeds.json").read_text())
Path(__file__).with_name("m2b_f122_forward_jumps.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2)[:3000])
