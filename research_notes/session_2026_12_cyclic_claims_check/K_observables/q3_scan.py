#!/usr/bin/env python3
"""Q3: map of local f_NL over (c, A) for two conversion widths and two coupling variants; convergence checks at (c, A) = (10, 0.8).
Declared grid: c = 6..14 step 1, A = 0.1..1.5 step 0.1, w in {0.6, 0.3}, variants 'sat' and 'exp'.
Extension added after the first results (c turned out to be irrelevant in variant 'sat'): map over (A, w) at c = 10, w in {0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2}."""
import json, math, sys, time
import numpy as np
import q3lib as q

out = {'declared_map': [], 'convergence': [], 'extension_A_w': []}
cs = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
As = [round(0.1*i, 1) for i in range(1, 16)]
t0 = time.time()


def point(c, A, w, variant, K=None):
    if K is None:
        K = q.calibrate_K(c, w, variant)
    V1 = A/K
    try:
        bg = q.run(c, V1, w, variant, 0.0, track_angle=True)
        d = q.derivs(c, V1, w, variant)
        amp = q.amplitude(c, d['N_chi'], variant)
        d.update(dict(c=c, A=A, w=w, variant=variant, V1=V1, K=K, angle_max=bg['angle_max'], conversion_efolds_5_95=bg['conversion_efolds_5_95'], **amp))
    except Exception as ex:
        d = dict(c=c, A=A, w=w, variant=variant, V1=V1, K=K, error=str(ex)[:200])
    return d


for variant in ('sat', 'exp'):
    for w in (0.6, 0.3):
        for c in cs:
            K = q.calibrate_K(c, w, variant)
            for A in As:
                d = point(c, A, w, variant, K)
                out['declared_map'].append(d)
            print(variant, w, c, 'done %.0fs' % (time.time() - t0), ' fNL row:', ' '.join('%7.2f' % r.get('fNL', float('nan')) for r in out['declared_map'][-len(As):]), flush=True)
        json.dump(out, open('q3_scan.json', 'w'), indent=1)

# convergence at the analogue of the quoted point
for variant in ('sat', 'exp'):
    for w in (0.6, 0.3):
        K = q.calibrate_K(10.0, w, variant)
        V1 = 0.8/K
        for h in (1e-3, 2e-3, 4e-3):
            for rtol in (1e-11, 1e-13):
                d = q.derivs(10.0, V1, w, variant, h=h, rtol=rtol)
                out['convergence'].append(dict(variant=variant, w=w, h=h, rtol=rtol, Hf=-1e4, N_chi=d['N_chi'], fNL=d['fNL'], fNL_3pt=d['fNL_3pt']))
        for Hf in (-1e3, -1e5):
            d = q.derivs(10.0, V1, w, variant, Hf=Hf)
            out['convergence'].append(dict(variant=variant, w=w, h=2e-3, rtol=1e-12, Hf=Hf, N_chi=d['N_chi'], fNL=d['fNL'], fNL_3pt=d['fNL_3pt']))
for r in out['convergence']:
    print('conv', r, flush=True)

for variant in ('sat', 'exp'):
    for w in (0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2):
        K = q.calibrate_K(10.0, w, variant)
        for A in As:
            out['extension_A_w'].append(point(10.0, A, w, variant, K))
        print('ext', variant, w, ' fNL row:', ' '.join('%7.2f' % r.get('fNL', float('nan')) for r in out['extension_A_w'][-len(As):]), flush=True)
json.dump(out, open('q3_scan.json', 'w'), indent=1)
print('total %.0fs' % (time.time() - t0))
