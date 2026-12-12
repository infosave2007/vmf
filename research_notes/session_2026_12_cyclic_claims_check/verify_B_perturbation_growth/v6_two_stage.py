#!/usr/bin/env python3
"""Verifier, B4 (c): 'ekpyrotic-like' contraction in the repo model.  Fluid p = w_c rho contracts from x = 1 to the bounce,
then (instantaneous switch on the comoving slice of the centre bounce, energy density continuous) radiation p = rho/3 expands
back to x = 1.  Own code v3_lib.  Data: P1 (density type, amplitude A) and V1 (curvature type, amplitude beta).
Outputs: G_pre, G_post, coefficient qdev_end/(amp x_b^(1/4)), exponent d ln qdev_end / d ln x_b between neighbouring x_b.
Pass/fail rule (declared.json): PASS only if G_post <= 10 at x_b = 1e8 and d ln G_post/d ln x_b <= 0.02."""
import json, time, math
from pathlib import Path
import v3_lib as L

out = {"runs": [], "summary": {}}
amp = 1e-4
for kind in ("P1", "V1"):
    for wn, wc in (("1/3", 1 / 3), ("1", 1.0), ("10", 10.0)):
        seq = []
        for xb in (1e6, 1e8, 1e10, 1e12):
            rows = []
            for n in (64, 128):
                t0 = time.time()
                r = L.evolve(xb, kind, amp, wc, w_post=1 / 3, n=n, rtol=1e-12, max_step=0.01)
                b, e, d0 = r["bounce"], r["end"], r["d0"]
                row = {"kind": kind, "w_contr": wn, "x_b": xb, "n": n, "amp": amp, "status": r["status"], "a0/a_b contraction": math.exp(r["bg"]["efolds"]),
                       "qdev0": d0["qdev"], "qdev_bounce": b["qdev"], "contrast_bounce/amp": b["contrast"] / amp, "qdev_end": e["qdev"],
                       "G_pre": b["qdev"] / d0["qdev"] if d0["qdev"] > 0 else None, "G_post": e["qdev"] / b["qdev"],
                       "coef = qdev_end/(amp x_b^(1/4))": e["qdev"] / (amp * xb ** 0.25), "constraints_max": r["cmax"], "wall_s": round(time.time() - t0, 1)}
                rows.append(row); out["runs"].append(row); print(json.dumps(row), flush=True)
            seq.append((xb, rows[-1]["qdev_end"], rows[-1]["G_post"], rows[-1]["coef = qdev_end/(amp x_b^(1/4))"],
                        abs(rows[0]["qdev_end"] / rows[1]["qdev_end"] - 1)))
        key = f"{kind}, w_contr={wn}"
        out["summary"][key] = {
            "x_b": [s[0] for s in seq], "G_post (n=128)": [s[2] for s in seq], "coef (n=128)": [s[3] for s in seq],
            "grid spread |n64/n128 - 1| of qdev_end": [s[4] for s in seq],
            "exponent d ln qdev_end/d ln x_b": [math.log(seq[i + 1][1] / seq[i][1]) / math.log(seq[i + 1][0] / seq[i][0]) for i in range(len(seq) - 1)],
            "exponent d ln G_post/d ln x_b": [math.log(seq[i + 1][2] / seq[i][2]) / math.log(seq[i + 1][0] / seq[i][0]) for i in range(len(seq) - 1)]}
        print(key, json.dumps(out["summary"][key]), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
