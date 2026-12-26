#!/usr/bin/env python3
"""D4: c_de=0, r=1. Own exact scan of delta0, minimised over the 7 standard numbers; delta0 minimum from a parabola-free exact refinement."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import refit as R
import vlib as V
D0 = [0.004, 0.008, 0.015, 0.025, 0.04, 0.07, 0.3]


def job(a):
    d, combo = a
    m = V.mask(combo, V.sizes())
    J = R.std_jac(0.0, 1.0, 0.04 if d < 0.2 else 0.3)
    r = R.gn(R.Q0, 0.0, 1.0, d, J, m, [], it=5)
    return {"delta0": d, "data": combo, **r}


if __name__ == "__main__":
    # gn keeps c_de>=0.011 only when it moves c; here c stays 0
    R.run([(R.Q0, 0.0, 1.0, d) for d in D0] + R.std_jobs(0.0, 1.0, 0.04) + R.std_jobs(0.0, 1.0, 0.3), 2)
    L = {f["data"]: f["chi2"] for f in json.loads((R.HERE / "refit.json").read_text())["fits"] if f["model"] == "lcdm"}
    with Pool(2, V.prepare) as p:
        rows = p.map(job, [(d, c) for c in V.COMBOS for d in D0], chunksize=1)
    out = []
    for c in V.COMBOS:
        rr = [r for r in rows if r["data"] == c]
        out.append({"data": c, "dchi2_vs_LCDM": {str(r["delta0"]): round(r["chi2"] - L[c], 2) for r in rr}, "h": {str(r["delta0"]): round(r["h"], 4) for r in rr}, "gain_left": max(r["gain_left"] for r in rr)})
        print(out[-1], flush=True)
    (R.HERE / "frozen.json").write_text(json.dumps(out, indent=1))
