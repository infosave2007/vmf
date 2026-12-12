#!/usr/bin/env python3
"""v2b: integrator study, scans of sigma / contrast / P for potential A, sigma and w for potential B,
and the fit of sigma to Delta N = 73.4161 (the tuning measurement)."""
import json, time
import numpy as np
from scipy.optimize import brentq
from vlib import PotA, PotB, Model, table
out = {}

def settled(pot, phib=2.5, ncyc=4, method='DOP853', rtol=1e-12, atol=1e-14, t_max=3e5):
    m = Model(pot); y0 = m.bounce_state(phib)
    cyc = m.run(y0, ncyc, method=method, rtol=rtol, atol=atol, t_max=t_max)
    return m, table(m, cyc, y0)

# 1. integrator study on the declared baseline A
st = {}
for method, rtol, atol in (('LSODA', 1e-11, 1e-13), ('DOP853', 1e-12, 1e-14), ('Radau', 1e-10, 1e-13), ('DOP853', 1e-13, 1e-15)):
    t0 = time.time(); m, rows = settled(PotA(), ncyc=4, method=method, rtol=rtol, atol=atol)
    st['%s rtol=%g' % (method, rtol)] = {'wall_s': time.time() - t0, 'Delta_N cycles 2..4': [r['Delta_N'] for r in rows[1:]],
                                           'phi_b mod P': [r['phi_b mod P'] for r in rows[1:]], 'max_abs_residual': max(r['max_abs_residual'] for r in rows),
                                           'E_turn': [r['E_turn'] for r in rows]}
    print(method, rtol, st['%s rtol=%g' % (method, rtol)])
out['integrator_study_A'] = st

def dN_A(**kw):
    m, rows = settled(PotA(**kw), ncyc=4)
    last = rows[-1]
    if 'status' in last:
        return None, rows
    return rows[-1]['Delta_N'], rows

def summarize(rows):
    last = rows[-1]
    if 'status' in last:
        return {'outcome': last['status'], 'N_end': last['N_end'], 'H_end': last['H_end'], 'cycles_done': len(rows) - 1,
                'Delta_N done': [r['Delta_N'] for r in rows[:-1]]}
    return {'Delta_N per cycle': [r['Delta_N'] for r in rows], 'Delta_phi/P': [r.get('Delta_phi/P') for r in rows],
            'n_phidot_zero': [r['n_phidot_zero'] for r in rows], 'N_contraction': rows[-1]['N_contraction'], 'max_abs_residual': max(r['max_abs_residual'] for r in rows)}

sc = {}
for s in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
    d, rows = dN_A(sigma=s); sc['sigma=%g' % s] = summarize(rows); print('sigma', s, d)
out['A_scan_sigma'] = sc
sc = {}
for c in (1e2, 1e3, 1e4, 1e5):
    d, rows = dN_A(V_DE=12.0/c); sc['contrast=%g' % c] = summarize(rows); print('contrast', c, d)
out['A_scan_contrast (sigma = 0.2, P = 10)'] = sc
sc = {}
for P in (5, 6, 7, 8, 10, 12):
    d, rows = dN_A(P=float(P)); sc['P=%g' % P] = summarize(rows); print('P', P, d)
out['A_scan_P (sigma = 0.2, contrast 1e3)'] = sc
sc = {}
for V0 in (0.3, 1.0, 3.0):
    d, rows = dN_A(V0=V0); sc['V0=%g' % V0] = summarize(rows); print('V0', V0, d)
out['A_scan_V0'] = sc
# potential B scans
sc = {}
for s in (0.1, 0.2, 0.4):
    for w in (1.0, 2.0, 4.0):
        m, rows = settled(PotB(sigma=s, w=w), ncyc=4)
        sc['sigma=%g w=%g' % (s, w)] = summarize(rows); print('B', s, w, rows[-1].get('Delta_N'))
out['B_scan'] = sc
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)

# 2. fit sigma to Delta N = 73.4161 for A at contrast 1e3 and at contrast 4000 (the quoted contrast), and for B
fit = {}
target = 73.4161
for label, mk in (('A contrast 1e3', lambda s: PotA(sigma=s)), ('A contrast 4000', lambda s: PotA(sigma=s, V_DE=0.003)), ('B', lambda s: PotB(sigma=s))):
    f = lambda s: settled(mk(s), ncyc=3)[1][-1]['Delta_N'] - target
    grid = [0.05, 0.08, 0.12, 0.2, 0.3, 0.5]
    vals = [f(s) for s in grid]
    br = None
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa*fb < 0:
            br = (a, b)
    if br is None:
        fit[label] = {'grid': grid, 'Delta_N - target': vals, 'note': 'no bracket'}; continue
    s_star = brentq(f, br[0], br[1], xtol=1e-13, rtol=1e-13)
    h = 1e-4*s_star
    slope = (f(s_star + h) - f(s_star - h))/(2*h)
    m, rows = settled(mk(s_star), ncyc=6)
    fit[label] = {'sigma_star': s_star, 'Delta_N cycles 1..6': [r['Delta_N'] for r in rows], 'dDeltaN/dsigma': slope,
                  'dlnDeltaN/dlnsigma': slope*s_star/target,
                  'relative precision of sigma for Delta N to 1e-4 (six digits)': abs(5e-5/slope)/s_star,
                  'relative precision of sigma for Delta N within 1 e-fold': abs(1.0/slope)/s_star,
                  'max_abs_residual': max(r['max_abs_residual'] for r in rows), 'min_phidot': min(r['min_phidot'] for r in rows),
                  'N_contraction': rows[-1]['N_contraction'], 'exp(-3 Delta N)': float(np.exp(-3*rows[-1]['Delta_N']))}
    print(label, fit[label])
out['fit_to_73.4161'] = fit
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
