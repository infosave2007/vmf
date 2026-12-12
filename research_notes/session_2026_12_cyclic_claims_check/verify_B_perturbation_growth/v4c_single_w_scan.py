#!/usr/bin/env python3
"""Verifier: single fluid through the bounce, scan of w around 1 (is w = 1 an isolated exception?).
G_net = qdev(x=1, expanding)/qdev(x=1, contracting) = G_pre * G_post."""
import json, math
from pathlib import Path
import v3_lib as L
out = {"runs": []}
for w in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
    for xb in (1e6, 1e8, 1e10):
        try:
            rs = [L.evolve(xb, "P1", 1e-5, w, n=n, rtol=1e-12, max_step=0.01) for n in (64, 128)]
        except ValueError as ex:
            out["runs"].append({"w": w, "x_b": xb, "status": str(ex)}); continue
        r = rs[1]; b, e, d0 = r["bounce"], r["end"], r["d0"]
        row = {"w": w, "x_b": xb, "status": r["status"], "a0/a_b": math.exp(r["bg"]["efolds"]), "G_pre": b["qdev"] / d0["qdev"], "G_post": e["qdev"] / b["qdev"],
               "G_net": e["qdev"] / d0["qdev"], "(a0/a_b)^(3w)": math.exp(3 * w * r["bg"]["efolds"]),
               "grid spread": abs(rs[0]["end"]["qdev"] / e["qdev"] - 1), "cM": r["cmax"]["cM"], "qdev_end": e["qdev"]}
        out["runs"].append(row); print(json.dumps(row), flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
