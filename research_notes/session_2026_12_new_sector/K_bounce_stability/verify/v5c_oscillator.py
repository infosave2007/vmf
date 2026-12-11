#!/usr/bin/env python3
"""Verifier step 5c: oscillator law, cleaner metrics.  Constants fixed at the bounce from D(t_b) and D at one neighbouring time
(no numerical derivative).  Metrics: (i) max|pred - D| / max|D| over the window (the builder's metric),
(ii) pred/D at both window edges (growth factor from the bounce), for windows x > 100 and x > 1e4."""
import json, sys, numpy as np
sys.argv = ['x']
from v2_lib import Grid, background, initial, Model
from scipy.integrate import DOP853

def series(xb, prof, A, m, n=256, order=8, rtol=1e-12, max_step=0.001):
    G = Grid(n, order); bg = background(xb); Y0 = initial(G, bg, prof, A); mod = Model(G, bg, Y0)
    sol = DOP853(mod.rhs, 0.0, Y0, t_bound=np.inf, rtol=rtol, atol=rtol*1e-3, max_step=max_step)
    Q = np.sin(m*G.chi)/(m*G.s); wgt = G.s**2; rows = []
    while True:
        sol.step()
        rt, Lam, Ut, P, u, x = np.split(sol.y, 6)
        lnx = np.log(x)
        # background from the volume average (n = 1 harmonic), not from the centre
        lnx1 = np.sum(wgt*lnx)/np.sum(wgt)
        rows.append([sol.t, lnx1, np.sum(Q*wgt*lnx)/np.sum(Q*Q*wgt), Ut[0]])
        if Ut.min() > 0 and x.max() <= 1.0: break
    return np.array(rows), bg

out = []
for (prof, m, xb, n) in (('P1', 3, 1e8, 256), ('P1', 3, 1e8, 512), ('P2', 4, 1e8, 256), ('P1', 3, 1e12, 256), ('P1', 3, 1e12, 512), ('P3', 5, 1e10, 256), ('P3', 4, 1e10, 256)):
    S, bg = series(xb, prof, 1e-5, m, n=n)
    t, lnx1, D = S[:, 0], S[:, 1], S[:, 2]
    a = (bg['C']/np.exp(lnx1))**0.25
    ib = int(np.argmin(a)); t = t - t[ib]
    w2 = (m*m - 1)/3.0; w = np.sqrt(w2)
    calH = np.gradient(np.log(a), t)
    f1 = np.cos(w*t) + calH/w*np.sin(w*t); f2 = np.sin(w*t) - calH/w*np.cos(w*t)
    i2 = ib + 40
    c = np.linalg.solve(np.array([[f1[ib], f2[ib]], [f1[i2], f2[i2]]]), [D[ib], D[i2]])
    pred = c[0]*f1 + c[1]*f2
    row = dict(prof=prof, n_harm=m, xb=xb, grid=n, D_bounce_over_A=float(D[ib]/1e-5), dt_fix=float(t[i2]))
    for xmin in (1e4, 1e2):
        j = np.where(np.exp(lnx1) > xmin)[0]
        row[f'x>{xmin:g}'] = dict(max_abs_dev_over_maxD=float(np.max(np.abs(pred[j] - D[j]))/np.max(np.abs(D[j]))),
                                  pred_over_D_contracting_edge=float(pred[j[0]]/D[j[0]]), pred_over_D_expanding_edge=float(pred[j[-1]]/D[j[-1]]),
                                  D_edge_over_D_bounce=float(D[j[-1]]/D[ib]), a_edge_over_a_bounce=float(a[j[-1]]/a[ib]))
    out.append(row); print(json.dumps(row), flush=True)
json.dump(out, open('v5c_oscillator.json', 'w'), indent=1)
