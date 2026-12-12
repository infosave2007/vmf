#!/usr/bin/env python3
"""B6 6.5 addendum: how many noisy reconstructions land on the forward-map discontinuity (err ~ 0.0175-0.0180 %)."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit as f122
m, a, l0 = 4.80, 0.88, f122.ELL_TRUE_KM
df_true = f122._kerr_hayward_echo_comb_hz(m, a, l0)
fc = np.arange(1, 9.0) * df_true
res = {}
for lvl in (0.01, 0.05):
    e, signed = [], []
    for s in range(1, 1001):
        rng = np.random.default_rng(s)
        if lvl == 0.05: rng.normal(0, 0.01, size=8)  # keep the script's draw order
        r = f122._inverse_reconstruct_ell(fc * (1 + rng.normal(0, lvl, size=8)), m, a)
        e.append(r["rel_error_pct"]); signed.append((r["ell_reconstructed_km"] / l0 - 1) * 100)
    e = np.array(e); signed = np.array(signed)
    res[f"noise_{lvl}"] = {"n": 1000, "frac_on_jump_err_0.0170_0.0185pct": float(np.mean((e > 0.0170) & (e < 0.0185))),
                           "median_err_pct": float(np.median(e)), "p95_err_pct": float(np.percentile(e, 95)), "max_err_pct": float(e.max()),
                           "gate_frac_lt_1pct": float(np.mean(e < 1.0)), "gate_frac_lt_3pct": float(np.mean(e < 3.0)),
                           "median_err_given_not_on_jump": float(np.median(e[(e < 0.0170) | (e > 0.0185)]))}
# continuous version of forward map: exact wall = argmin of Delta via fine grid; compare df and local slope
Path(__file__).with_name("m2c_f122_jump_capture.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
