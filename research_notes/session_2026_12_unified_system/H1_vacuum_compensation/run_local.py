#!/usr/bin/env python3
"""Second, denser grid of exact residuals around the valley, used only for the profile of r and the errors.

delta0 of the rule: r in [0.5,1.1], c_de/cm(r) in [0.55,1]. delta0=0.1 is POST HOC: r in [0.2,1.1], c_de/cm in [0.35,1].
"""
import json, sys, time
from multiprocessing import Pool

import numpy as np

import h1lib as H
from run_grid import cheb, cmax, cms, ev, bary, R as R0

GRID = {**{d: (cheb(6, 0.55, 1.0), cheb(7, 0.5, 1.1)) for d in (0.3, 0.5, 1.0, 2.0)}, 0.1: (cheb(7, 0.35, 1.0), cheb(8, 0.2, 1.1))}


def cm_local(d, r):
    if d == 0.1:
        C = json.loads((H.WORK / "cm01.json").read_text())
        return float(np.polyval(C, r))
    return float(bary(R0, r) @ cms()[d])


def jobs():
    return [(tuple(H.CEN), t * cm_local(d, r), r, d, False) for d in (0.3, 1.0, 0.5, 0.1, 2.0) for r in GRID[d][1] for t in GRID[d][0]]


if __name__ == "__main__":
    f = H.WORK / "cm01.json"
    if not f.exists():
        rs = [0.2, 0.5, 0.8, 1.1]
        with Pool(2) as p:
            c = p.map(cmax, [(r, 0.1) for r in rs])
        f.write_text(json.dumps(np.polyfit(rs, c, 2).tolist()))
        print("cm(delta0=0.1)", rs, c, flush=True)
    t0, J = time.time(), jobs()
    print("jobs", len(J), flush=True)
    with Pool(2, H.setup) as pool:
        for i, (ok, dt) in enumerate(pool.imap(ev, J)):
            if ok is not True or i % 20 == 0:
                print(i, ok, round(dt, 1), round(time.time() - t0), flush=True)
    print("done", time.time() - t0)
