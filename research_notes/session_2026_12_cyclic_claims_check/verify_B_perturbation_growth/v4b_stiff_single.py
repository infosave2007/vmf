#!/usr/bin/env python3
"""Verifier: single stiff fluid w = 1 through the bounce with larger amplitudes (noise check for v4)."""
import json
from pathlib import Path
import v3_lib as L
out = {"runs": []}
for xb in (1e4, 1e6, 1e8):
    for A in (1e-3, 1e-4, 1e-5):
        for n in (64, 128):
            r = L.evolve(xb, "P1", A, 1.0, n=n, rtol=1e-12, max_step=0.01)
            b, e, d0 = r["bounce"], r["end"], r["d0"]
            post = [s["qdev"] for s in r["ser"] if s["phase"] == "post"]
            row = {"x_b": xb, "A": A, "n": n, "status": r["status"], "G_pre": b["qdev"] / d0["qdev"], "G_post": e["qdev"] / b["qdev"],
                   "qdev_end/A": e["qdev"] / A, "min qdev post / qdev bounce": min(post) / b["qdev"], "cM": r["cmax"]["cM"]}
            out["runs"].append(row); print(json.dumps(row), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
