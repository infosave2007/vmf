#!/usr/bin/env python3
"""Verifier step 5b: oscillator law, constants fixed at the bounce (D and dD/dt there), prediction over the whole x > xmin window.
   delta_E = c1 cos(w t) + c2 sin(w t);  D = delta_E - (calH/w^2) delta_E';  calH = a'/a measured from the run.
   (My first attempt, v5_laws.py part (a), fixed the constants from two close early points and was ill-conditioned: deviations 14-85 %.
    It is kept in v5_log.txt as a failed test of mine.)"""
import json, numpy as np
from v5_laws import series
out = []
for (prof, m, xb) in (('P1', 3, 1e8), ('P2', 4, 1e8), ('P2', 2, 1e8), ('P1', 3, 1e12), ('P3', 5, 1e10), ('P3', 4, 1e10)):
    S = series(xb, prof, 1e-5, nharm=(m,), max_step=0.001)
    t, a, xc, D = S[:, 0], S[:, 1], S[:, 2], S[:, 10]
    ib = int(np.argmin(a)); t = t - t[ib]
    w2 = (m*m - 1)/3.0; w = np.sqrt(w2)
    calH = np.gradient(np.log(a), t)
    dH = np.gradient(calH, t)
    Dp = np.gradient(D, t)
    c1 = D[ib]                                   # at the bounce calH = 0: D = delta_E
    c2 = Dp[ib]/(1 - dH[ib]/w2)/w                # D' = delta_E' (1 - calH'/w^2) + calH delta_E
    dE = c1*np.cos(w*t) + c2*np.sin(w*t); dEp = w*(-c1*np.sin(w*t) + c2*np.cos(w*t))
    pred = dE - calH/w2*dEp
    row = dict(prof=prof, n=m, xb=xb, D_bounce_over_A=float(D[ib]/1e-5))
    for xmin in (1e4, 1e2, 10):
        j = np.where(xc > xmin)[0]
        row[f'max_dev_rel_x>{xmin:g}'] = float(np.max(np.abs(pred[j] - D[j])/np.maximum(np.abs(D[j]), 1e-3*np.max(np.abs(D[j])))))
        row[f'D_growth_bounce_to_edge_x>{xmin:g}'] = float(abs(D[j[-1]]/D[ib])); row[f'a_ratio_x>{xmin:g}'] = float(a[j[-1]]/a[ib])
    out.append(row); print(row, flush=True)
json.dump(out, open('v5b_oscillator.json', 'w'), indent=1)
