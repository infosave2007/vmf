#!/usr/bin/env python3
"""Verifier: own code against task K published numbers for radiation (sanity) and G_pre / G_post split."""
import json, sys, time
from pathlib import Path
import numpy as np
import v3_lib as L

out = {"note": "G_pre = qdev(bounce)/qdev(start, x=1 contracting); G_post = qdev(end, x=1 expanding)/qdev(bounce); c = qdev(end)/(A x_b^(1/4)); task K: c = 0.395 for P1 (K_bounce_stability/REPORT_RU.md:107)", "runs": []}
for xb in (1e4, 1e6, 1e8, 1e10):
    for n in (64, 128):
        t0 = time.time()
        r = L.evolve(xb, "P1", 1e-6, 1 / 3, n=n)
        b, e, d0 = r["bounce"], r["end"], r["d0"]
        pre = [s["qdev"] for s in r["ser"] if s["phase"] == "pre"]
        row = {"x_b": xb, "n": n, "status": r["status"], "efolds": r["bg"]["efolds"], "qdev0": d0["qdev"], "qdev_bounce": b["qdev"], "qdev_end": e["qdev"],
               "qdev_min_pre": min(pre), "contrast_bounce/A": b["contrast"] / 1e-6,
               "G_pre": b["qdev"] / d0["qdev"], "G_post": e["qdev"] / b["qdev"], "c = qdev_end/(A x_b^(1/4))": e["qdev"] / (1e-6 * xb ** 0.25),
               "constraints_max": r["cmax"], "a_c bounce": b["a_c"], "wall_s": round(time.time() - t0, 1)}
        out["runs"].append(row); print(json.dumps(row), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
