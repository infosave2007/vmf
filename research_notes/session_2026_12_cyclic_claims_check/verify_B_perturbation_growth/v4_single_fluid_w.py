#!/usr/bin/env python3
"""Verifier, B4 in the repo model, single fluid p = w rho through the bounce (own code v3_lib).
Measured: G_pre, G_post, and the LOCAL rate d ln qdev / d ln a_c in the expanding phase at given x_c, by finite differences
of the time series (no growth formula inside the measurement).  The checker's closed law
lambda = 3w - (3/2)(1+w)/(1+x) is printed NEXT to the measurement only for comparison.
Pass/fail rule declared in declared.json before running."""
import json, time
from pathlib import Path
import numpy as np
import v3_lib as L

def local_rates(ser, targets):
    post = [s for s in ser if s["phase"] == "post"]
    la = np.log([s["a_c"] for s in post]); lq = np.log([s["qdev"] for s in post]); lx = np.log([s["x_c"] for s in post])
    res = {}
    for xt in targets:
        i = int(np.argmin(np.abs(lx - np.log(xt))))
        if i < 3 or i > len(post) - 4 or abs(lx[i] - np.log(xt)) > 0.5:
            continue
        j0, j1 = max(0, i - 3), min(len(post) - 1, i + 3)
        res[f"x={xt:g}"] = float((lq[j1] - lq[j0]) / (la[j1] - la[j0]))
    return res

out = {"runs": []}
cases = [(1 / 3, 1e4), (1 / 3, 1e8), (1.0, 1e4), (1.0, 1e8), (10.0, 1e6), (10.0, 1e8), (0.0, 1e4), (0.0, 1e8)]
for w, xb in cases:
    for (n, A, rtol) in ((64, 1e-6, 1e-11), (128, 1e-6, 1e-12), (128, 1e-8, 1e-12)):
        t0 = time.time()
        try:
            r = L.evolve(xb, "P1", A, w, n=n, rtol=rtol, max_step=0.01)
        except Exception as ex:
            row = {"w": w, "x_b": xb, "n": n, "A": A, "status": f"exception {ex}"}; out["runs"].append(row); print(json.dumps(row), flush=True); continue
        b, e, d0 = r["bounce"], r["end"], r["d0"]
        row = {"w": w, "x_b": xb, "n": n, "A": A, "rtol": rtol, "status": r["status"], "efolds_each_side": r["bg"]["efolds"],
               "qdev0": d0["qdev"], "qdev_bounce": b["qdev"] if b else None, "qdev_end": e["qdev"],
               "G_pre": b["qdev"] / d0["qdev"] if b else None, "G_post": e["qdev"] / b["qdev"] if b else None,
               "x_c_end": e["x_c"], "constraints_max": r["cmax"], "wall_s": round(time.time() - t0, 1)}
        tg = [xt for xt in (3.0, 10.0, 30.0, 100.0, 1e3, 1e4) if xt < xb / 30]
        lr = local_rates(r["ser"], tg)
        row["local_rate_measured"] = lr
        row["checker_formula_for_comparison"] = {k: 3 * w - 1.5 * (1 + w) / (1 + float(k[2:])) for k in lr}
        out["runs"].append(row); print(json.dumps(row), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
