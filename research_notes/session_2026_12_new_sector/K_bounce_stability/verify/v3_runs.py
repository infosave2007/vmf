#!/usr/bin/env python3
"""Verifier step 3: required-set subset, linear growth law, nonlinear regime; every case at >= 2 resolutions."""
import json, sys, numpy as np
from multiprocessing import Pool
from v2_lib import evolve

def run(args):
    tag, xb, prof, A, n, order, rtol, method = args
    r = evolve(xb, prof, A, n=n, order=order, rtol=rtol, method=method, t_wall=900.0)
    r.pop('hist')
    r['tag'] = tag
    r['s'] = abs(A)*xb**0.25
    r['c_lin'] = r['qdev_end']/(abs(A)*xb**0.25) if A != 0 else None
    pk = r['peak'] or {}
    print(f"{tag:10s} xb={xb:.0e} {prof} A={A:+.0e} n={n} o={order} rtol={rtol:.0e} {method} {r['status']:12s} K={r['Kmax']:.6g} pre={r['Kmax_pre']:.6f} "
          f"qdev_end={r['qdev_end']:.5g} c={r['c_lin'] if r['c_lin'] is None else round(r['c_lin'],5)} cons={max(r['cmax'].values()):.1e} nGam={r['nGam']} "
          f"peak(x,u,chi)=({pk.get('xK',0):.4g},{pk.get('uK',0):.4g},{pk.get('chiK',0):.4f}) wall={r['wall']}", flush=True)
    return r

cases = []
# required-set subset
for xb in (10, 1e2, 1e3, 1e4):
    for prof in ('P1', 'P2', 'P3', 'V1'):
        for A in (1e-2, 1e-5, 1e-8):
            for (n, order, rtol) in ((64, 6, 1e-10), (128, 8, 1e-12)):
                cases.append(('required', xb, prof, A, n, order, rtol, 'DOP853'))
# sign-flipped V1
for (xb, A) in ((1e3, -1e-2), (1e4, -5e-3)):
    for (n, order, rtol) in ((128, 6, 1e-10), (256, 6, 1e-11), (512, 8, 1e-12)):
        cases.append(('V1neg', xb, 'V1', A, n, order, rtol, 'DOP853'))
# linear growth
for prof in ('P1', 'P2', 'P3'):
    for xb in (1e6, 1e8, 1e10, 1e12):
        for (n, order, rtol) in ((128, 6, 1e-11), (256, 8, 1e-12)):
            cases.append(('linear', xb, prof, 1e-5, n, order, rtol, 'DOP853'))
# nonlinear P1
for xb in (1e8, 1e9, 1e10, 1e11, 1e12):
    for (n, order, rtol, meth) in ((128, 6, 1e-10, 'DOP853'), (256, 6, 1e-11, 'DOP853'), (512, 8, 1e-12, 'DOP853')):
        cases.append(('nonlin', xb, 'P1', 1e-2, n, order, rtol, meth))
cases.append(('nonlin', 1e10, 'P1', 1e-2, 256, 6, 1e-9, 'RK45'))
# same s, other (A, xb)
for (A, xb) in ((1e-1, 1e6), (1e-3, 1e14)):
    for (n, order, rtol) in ((256, 6, 1e-11), (512, 8, 1e-12)):
        cases.append(('same_s', xb, 'P1', A, n, order, rtol, 'DOP853'))
# stable sign and other profiles
for (prof, A, xb) in (('P1', -1e-2, 1e10), ('P1', -1e-2, 1e12), ('P2', 1e-2, 1e12), ('P3', 1e-2, 1e12)):
    for (n, order, rtol) in ((256, 6, 1e-11), (512, 8, 1e-12)):
        cases.append(('other', xb, prof, A, n, order, rtol, 'DOP853'))

if __name__ == '__main__':
    with Pool(4) as pool:
        res = pool.map(run, cases, chunksize=1)
    json.dump(res, open('v3_runs.json', 'w'), indent=1, default=float)
