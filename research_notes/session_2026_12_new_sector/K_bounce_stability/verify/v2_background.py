#!/usr/bin/env python3
"""Verifier step 2: homogeneous background through the bounce with my code; two resolutions / tolerances / orders."""
import json, numpy as np
from v2_lib import evolve, background, K_exact_bg
ELL = 2.2017
out = []
for xb in (10, 1e2, 1e3, 1e4, 1e8):
    bg = background(xb)
    row = dict(xb=xb, r_b_exact_km=ELL*bg['ab'], K_b_exact=K_exact_bg(xb), runs=[])
    for (n, order, rtol, meth) in ((32, 6, 1e-10, 'DOP853'), (64, 8, 1e-12, 'DOP853'), (32, 6, 1e-9, 'RK45')):
        r = evolve(xb, 'H0', 0.0, n=n, order=order, rtol=rtol, method=meth)
        b = r['bounce']
        row['runs'].append(dict(n=n, order=order, rtol=rtol, method=meth, status=r['status'], r_b_km=ELL*b['a_c'], x_b=b['x_c'], K_b=b['Kmax'],
                                Kmax_window=r['Kmax'], rel_err_r=abs(b['a_c']/bg['ab'] - 1), rel_err_xb=abs(b['x_c']/xb - 1),
                                rel_err_K=abs(b['Kmax']/K_exact_bg(xb) - 1), x_end=r['end']['xmax'], cons=r['cmax'], nstep=r['nstep']))
        print(xb, n, order, rtol, meth, r['status'], 'r_b', ELL*b['a_c'], 'x_b', b['x_c'], 'K_b', b['Kmax'], 'Kmax', r['Kmax'], r['cmax'], flush=True)
    out.append(row)
json.dump(out, open('v2_background.json', 'w'), indent=1)
