#!/usr/bin/env python3
"""Verifier step 4: expansion-type data at the task amplitudes (1e-5, 1e-8) with the unstable sign; large |beta|."""
import json, numpy as np
from multiprocessing import Pool
from v2_lib import evolve, background

def run(args):
    tag, xb, A, n, order, rtol = args
    bg = background(xb)
    beta = 2*A*bg['a0']**2*bg['H0']**2
    r = evolve(xb, 'V1', A, n=n, order=order, rtol=rtol, t_wall=300.0)
    r.pop('hist'); r['tag'] = tag; r['beta'] = beta
    b = r['bounce'] or {}
    pk = r['peak'] or {}
    print(f"{tag:8s} xb={xb:.0e} A={A:+.0e} beta={beta:+.3g} n={n} {r['status']:13s} K={r['Kmax']:.5g} Kpre={r['Kmax_pre']:.5f} contrast_b={b.get('contrast', float('nan')):.4g} "
          f"qdev_end={r['qdev_end']:.4g} qmin={r['qmin']:.3g} cons={max(r['cmax'].values()):.1e} nGam={r['nGam']} peak(x,u)=({pk.get('xK',0):.4g},{pk.get('uK',0):.4g}) wall={r['wall']}", flush=True)
    return r

cases = []
for (xb, A) in ((1e8, -1e-5), (1e8, -3e-6), (1e10, -1e-7), (1e10, -3e-7), (1e10, -1e-6), (1e12, -1e-8), (1e12, -3e-8), (1e12, -1e-7),
                (1e8, +1e-5), (1e12, +1e-7)):
    for (n, order, rtol) in ((128, 6, 1e-10), (256, 6, 1e-11), (512, 8, 1e-12)):
        cases.append(('task_amp', xb, A, n, order, rtol))
for xb in (1e4, 1e6):
    for beta in (-0.9, -0.5, 1, 3, 10, 30):
        A = beta/np.sqrt(xb)
        for (n, order, rtol) in ((256, 6, 1e-10), (512, 6, 1e-11)):
            cases.append(('bigbeta', xb, A, n, order, rtol))
if __name__ == '__main__':
    with Pool(4) as pool:
        res = pool.map(run, cases, chunksize=1)
    json.dump(res, open('v4_extra.json', 'w'), indent=1, default=float)
