#!/usr/bin/env python3
"""v2c: is the cycle an attractor? Return map phi_b -> phi_b' on the section H = 0, Hdot > 0.
Analytic claim to test: 3D flow (phi, phidot, H) has divergence -3H, constraint C = 3H^2 - F(E) is conserved (neutral direction),
so the nontrivial Floquet multiplier of a periodic orbit is exp(-3 Delta N) for any F and V."""
import json
import numpy as np
from vlib import PotA, PotB, Model, table
out = {}
KW = dict(method='DOP853', rtol=1e-13, atol=1e-15, t_max=3e5)

def ret(m, phib, sign=1.0, n=1):
    y0 = m.bounce_state(phib, sign=sign)
    cyc = m.run(y0, n, **KW)
    return table(m, cyc, y0)

def fixed_point(m, phib, sign=1.0, nmax=60, mirror=False):
    P = m.pot.P
    hist = []
    for i in range(nmax):
        rows = ret(m, phib, sign)
        if 'status' in rows[-1]:
            return None, None, hist
        new = rows[-1]['phi_b']
        if mirror:
            new = -new       # potential B: next bounce is the mirror image
        else:
            new = np.mod(new, P)
        hist.append((new, rows[-1]['Delta_N'], rows[-1].get('Delta_phi/P'), rows[-1]['n_phidot_zero']))
        if abs(new - phib) < 3e-13:
            return new, rows[-1]['Delta_N'], hist
        phib = new
    return phib, hist[-1][1], hist

def multiplier(m, phis, dN, mirror=False):
    res = {}
    for eps in (1e-6, 1e-5, 1e-4):
        a = ret(m, phis + eps)[-1]['phi_b']; b = ret(m, phis - eps)[-1]['phi_b']
        if mirror:
            a, b = -a, -b
        res['eps=%g' % eps] = float((a - b)/(2*eps))
    res['exp(-3 Delta N)'] = float(np.exp(-3*dN)); res['Delta_N'] = dN
    res['ratio numeric/analytic (eps=1e-5)'] = res['eps=1e-05']/res['exp(-3 Delta N)']
    return res

cases = [('A P=7', Model(PotA(P=7.0)), 2.5, False), ('A P=7.3', Model(PotA(P=7.3)), 2.5, False), ('A contrast 1e5', Model(PotA(V_DE=1.2e-4)), 2.5, False),
         ('A P=6.6 sigma=0.4', Model(PotA(P=6.6, sigma=0.4)), 2.5, False),
         ('B sigma=2 w=0.5', Model(PotB(sigma=2.0, w=0.5)), 2.5, True), ('B sigma=4 w=0.4', Model(PotB(sigma=4.0, w=0.4)), 2.5, True),
         ('B sigma=8 w=0.4', Model(PotB(sigma=8.0, w=0.4)), 2.5, True)]
for name, m, p0, mirror in cases:
    phis, dN, hist = fixed_point(m, p0, mirror=mirror)
    o = {'history (phi_b, Delta_N, Delta_phi/P, n_phidot_zero), first 8': [list(h) for h in hist[:8]], 'iterations': len(hist)}
    if phis is None or len(hist) >= 60:
        o['outcome'] = 'no fixed point found in 60 cycles'
    else:
        o['fixed point phi_b'] = phis; o['multiplier'] = multiplier(m, phis, dN, mirror=mirror)
        # finite perturbations
        pert = {}
        for d in (1e-6, 1e-3, 1e-1):
            ph = phis + d; seq = []
            for k in range(6):
                rows = ret(m, ph)
                if 'status' in rows[-1]:
                    seq.append('lost'); break
                ph = -rows[-1]['phi_b'] if mirror else np.mod(rows[-1]['phi_b'], m.pot.P)
                seq.append(float(ph - phis))
            pert['delta=%g' % d] = seq
        o['distance from the fixed point after 1..6 cycles'] = pert
    out[name] = o
    print(name, json.dumps(o)[:1500])
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)

# global: starts all around the circle on the fitted 73.4161 cycle (A, contrast 1e3, sigma fitted in v2b)
fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
m = Model(PotA(sigma=fit['A contrast 1e3']['sigma_star']))
glob = []
for phib in np.linspace(0.0, 10.0, 41)[:-1]:
    try:
        y0 = m.bounce_state(phib)
    except Exception as e:
        glob.append({'phi_b0': float(phib), 'outcome': 'no bounce state'}); continue
    cyc = m.run(y0, 3, method='DOP853', rtol=1e-12, atol=1e-14, t_max=3e5)
    rows = table(m, cyc, y0)
    glob.append({'phi_b0': float(phib), 'Delta_N': [r.get('Delta_N') for r in rows], 'phi_b mod P': [r.get('phi_b mod P') for r in rows],
                 'n_phidot_zero': [r.get('n_phidot_zero') for r in rows], 'status': rows[-1].get('status', 'ok')})
out['global starts on the fitted 73.4161 cycle (A)'] = glob
pb = [g['phi_b mod P'][-1] for g in glob if g.get('status') == 'ok']
out['global summary'] = {'starts': len(glob), 'ok': len(pb), 'spread of phi_b mod P after 3 cycles': float(max(pb) - min(pb)) if pb else None,
                         'Delta_N cycle 3 min,max': [min(g['Delta_N'][-1] for g in glob if g.get('status') == 'ok'), max(g['Delta_N'][-1] for g in glob if g.get('status') == 'ok')],
                         'Delta_N cycle 1 min,max': [min(g['Delta_N'][0] for g in glob if g.get('status') == 'ok'), max(g['Delta_N'][0] for g in glob if g.get('status') == 'ok')]}
print(out['global summary'])
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
