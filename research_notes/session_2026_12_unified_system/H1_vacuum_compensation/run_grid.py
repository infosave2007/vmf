#!/usr/bin/env python3
"""Exact residual vectors on the (t, r) grid, c_de=t*cm(r), and Jacobians in the 7 standard parameters.

cm(r) is the c_de at which h(theta fixed)=0.62. Everything is cached; rerun continues.
usage: run_grid.py grid|jac|c0 [workers]
"""
import json, sys, time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq

import h1lib as H

D0 = (0.3, 0.5, 1.0, 2.0)
NT, NR, RMAX = 9, 8, 1.5
D4 = 0.5 * (1 - np.cos(np.pi * (np.arange(9)) / 8)) * 2.2


def cheb(n, a, b):
    return a + (b - a) * 0.5 * (1 - np.cos(np.pi * np.arange(n) / (n - 1)))


TMIN = 0.3  # c_de below 0.3 cm(r) is never near a minimum; the LCDM corner is fitted separately
T, R = cheb(NT, TMIN, 1.0), cheb(NR, 0.0, RMAX)
JPTS = ((0.35, 0.3), (0.8, 0.5), (0.8, 1.2))


def cmax(job):
    r, d = job

    def f(c):
        try:
            return H.find_h(H.CEN, c, r, d) - 0.62
        except Exception:
            return -0.1
    c = 0.4
    while f(c + 0.2) > 0:
        c += 0.2
    lo, hi = c, c + 0.2
    for _ in range(22):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    return lo


def ev(job):
    q, c, r, d, lc = job
    t = time.time()
    try:
        v, der = H.exact(np.array(q), c, r, d, lcdm=lc)
        return True, time.time() - t
    except Exception as e:
        return f"{str(e)[:120]} c={c} r={r} d={d}", time.time() - t


def bary(nodes, x):
    """Barycentric weights of Chebyshev-Lobatto nodes at x."""
    n = len(nodes)
    w = (-1.0)**np.arange(n)
    w[0] *= .5; w[-1] *= .5
    dx = x - nodes
    if np.any(np.abs(dx) < 1e-13):
        return (np.abs(dx) < 1e-13).astype(float)
    return w / dx / np.sum(w / dx)


def cms():
    f = H.WORK / "cm.json"
    if not f.exists():
        jobs = [(r, d) for d in D0 for r in R]
        with Pool(2) as p:
            c = p.map(cmax, jobs, chunksize=1)
        f.write_text(json.dumps({str(d): c[i * NR:(i + 1) * NR] for i, d in enumerate(D0)}))
    return {float(k): np.array(v) for k, v in json.loads(f.read_text()).items()}


def jobs_of(kind):
    C, out = cms(), []
    if kind == "grid":
        out = [(tuple(H.CEN), t * C[d][j], r, d, False) for d in (1.0, 0.5, 0.3, 2.0) for j, r in enumerate(R) for t in T]
    pts = [(t * (bary(R, r) @ C[d]), r, d, False) for d in (1.0, 0.5, 0.3, 2.0) for t, r in JPTS]
    if kind == "c0":
        out = [(tuple(H.CEN), 0.0, 1.0 if d > 0 else 0.0, max(d, 0.3) if d == 0 else d, False) for d in D4]
        pts = [(0.0, 1.0, 0.2, False), (0, 0, 0, True)]
    if kind in ("jac", "c0"):
        for c, r, d, lc in pts:
            for i in range(6):
                for sg in (-0.7, 0.7):
                    q = H.CEN.copy(); q[i] += sg * H.SIG[i]
                    out.append((tuple(q), c, r, d, lc))
            out.append((tuple(H.CEN), c, r, d, lc))
    return out


if __name__ == "__main__":
    t0 = time.time()
    jobs = jobs_of(sys.argv[1])
    print("jobs", len(jobs), flush=True)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2, H.setup) as pool:
        for i, (ok, dt) in enumerate(pool.imap(ev, jobs)):
            if ok is not True or i % 20 == 0:
                print(i, ok, round(dt, 1), round(time.time() - t0), flush=True)
    print("done", time.time() - t0)
