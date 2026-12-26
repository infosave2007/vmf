#!/usr/bin/env python3
"""Gaussian error of r at my free-r minima, and V_freeze-2 delta0 x_s there (cached vectors)."""
import json, numpy as np
import refit as R, vlib as V
V.prepare(); F = json.loads((R.HERE / "refit.json").read_text())["fits"]; out = []
C = {f["delta0"]: f["scan_c"][-1] for f in F if f["model"] == "r1"}
for f in F:
    if f["model"] != "free" or f["delta0"] == 0.04:
        continue
    d, q, c, r, m = f["delta0"], np.array(f["q"]), f["c_de"], f["r"], V.mask(f["data"], V.sizes())
    v = V.exact(q, c, r, d)[0]
    A = np.column_stack([R.std_jac(0.6 * C[d], 1.0, d), (V.exact(q, c + .01, r, d)[0] - v) / .01, (V.exact(q, c, r + .01, d)[0] - v) / .01])[m]
    s = np.sqrt(np.linalg.inv(A.T @ A)[8, 8])
    out.append({"delta0": d, "data": f["data"], "r": r, "sigma_r": float(s), "sigmas_from_1": float((1 - r) / s), "V_minus_2ds_over_x0": f["V_freeze"] * (1 - r)}); print(out[-1])
(R.HERE / "sigma_r.json").write_text(json.dumps(out, indent=1))
