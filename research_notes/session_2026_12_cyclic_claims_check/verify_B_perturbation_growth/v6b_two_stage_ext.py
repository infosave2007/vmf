#!/usr/bin/env python3
"""Verifier, extension of v6: two-stage runs (w_contr = 10, then radiation) at larger x_b, to see whether the coefficients
qdev_end/(amp x_b^(1/4)) keep drifting.  amp = 1e-6.  This is the code that produced v6b_two_stage_ext.json and v6b_log.txt
(it was first run inline; saved here unchanged)."""
import json, math, time
from pathlib import Path
import v3_lib as L
out = {"note": "extension of v6: two-stage runs (w_contr = 10 then radiation) to larger x_b, to see whether the density-type coefficient keeps drifting. amp = 1e-6.", "runs": []}
amp = 1e-6
for kind in ("P1", "V1"):
    for xb in (1e14, 1e16, 1e18, 1e20):
        for n in (64, 128):
            t0 = time.time()
            r = L.evolve(xb, kind, amp, 10.0, w_post=1 / 3, n=n, rtol=1e-12, max_step=0.01, max_steps=2000000)
            b, e, d0 = r["bounce"], r["end"], r["d0"]
            row = {"kind": kind, "x_b": xb, "n": n, "status": r["status"], "a0/a_b contraction": math.exp(r["bg"]["efolds"]),
                   "qdev0": d0["qdev"], "qdev_bounce": b["qdev"], "contrast_bounce/amp": b["contrast"] / amp, "qdev_end": e["qdev"],
                   "G_post": e["qdev"] / b["qdev"], "coef": e["qdev"] / (amp * xb ** 0.25), "constraints_max": r["cmax"], "wall_s": round(time.time() - t0, 1)}
            out["runs"].append(row); print(json.dumps(row), flush=True)
            Path("v6b_two_stage_ext.json").write_text(json.dumps(out, indent=1))
