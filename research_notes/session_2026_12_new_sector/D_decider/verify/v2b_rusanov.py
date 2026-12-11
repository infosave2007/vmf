#!/usr/bin/env python3
"""Verifier V2b: same problem with the Rusanov (local Lax-Friedrichs) flux and theta-frozen faces, to test
the builder's claim that B4's 9.6 M^2 (M = 2 ell) is a Rusanov/branch-winding artifact.
Records min theta inside the ball (branch winding) and the lifetime measured from the analytic horizon time."""
import json, math, sys, time
import numpy as np
import v2_dynamics as V

def run(M, dx, R0fac=4.0, cfl=0.4):
    rp, rm = V.horizons(M)
    X = 2.2*rp + 4
    N = int(round(X/dx)); dx = X/N
    xe = np.linspace(0, X, N+1); xc = 0.5*(xe[1:]+xe[:-1]); xf = xe[1:-1]
    R0 = R0fac*M
    m0 = np.where(xc < R0, M*(xc/R0)**3, M)
    B = xc**2*(-np.arcsin(np.sqrt(2*m0/xc**3)))
    tb = math.sqrt((R0**3-2*M)/(4.5*M)); thor = tb - math.sqrt((rp**3-2*M)/(4.5*M))
    t = 0; on = off = None; thmin = 0
    while t < tb + 3*8*math.pi*M**2/3 + 50:
        th = B/xc**2
        tl, tr = th[:-1], th[1:]
        FL, FR = V.Fth(tl, xf), V.Fth(tr, xf)
        a = np.maximum(np.abs(0.5*xf*np.sin(2*tl)), np.abs(0.5*xf*np.sin(2*tr)))
        G = 0.5*(FL+FR) - 0.5*a*xf**2*(tr-tl)
        Fall = np.concatenate([[0.0], G, [M]])
        smax = max(a.max(), 1e-3)
        dt = cfl*dx/smax
        B = B - dt/dx*np.diff(Fall); t += dt
        th = B/xc**2
        thmin = min(thmin, th.min())
        trapped = bool((0.5*xc*np.sin(2*th) < -1).any())
        if trapped and on is None: on = t
        if on is not None and t > tb and not trapped: off = t; break
    return {"M": M, "dx": dx, "t_hor": thor, "on": on, "off": off,
            "life_from_analytic_horizon": (off - thor) if off else None,
            "life_over_M2": (off - thor)/M**2 if off else None, "theta_min_over_pi": thmin/math.pi}

out = []
for M, dx in ((2.0, 0.02), (2.0, 0.01), (2.0, 0.005)):
    t0 = time.time(); r = run(M, dx); r["wall"] = time.time()-t0; print(r, flush=True); out.append(r)
from pathlib import Path
Path(__file__).with_name("v2b_results.json").write_text(json.dumps(out, indent=1, default=float))
