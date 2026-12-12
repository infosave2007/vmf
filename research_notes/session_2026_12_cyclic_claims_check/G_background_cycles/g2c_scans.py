#!/usr/bin/env python3
"""X2: how Delta N depends on the plateau slope, width and contrast; how finely sigma must be set for 73.4161.
This script SCANS parameters on purpose: the scan is the measurement of tuning."""
import json, time
import numpy as np
from scipy.optimize import brentq
from glib import Pot, Model, cycle_table

# ATTEMPT LOG (protocol): attempt 1 = declared baseline kappa = 150. It cycles at sigma = 0.30 (Delta N = 141.83) and at sigma = 0.8,
# but for 0.4 <= sigma <= 0.7 the potential has a parasitic local minimum on the plateau edge (phi = 11.15, barrier 7e-7 at sigma = 0.5):
# the field is trapped, phidot changes sign thousands of times, eternal de Sitter, no turnaround (see g2c_attempt1_trap.json).
# attempt 2 = wider well kappa = 20 (no local minimum for any sigma checked). All scans below use attempt 2.
BASE = dict(V_DE=0.003, P=12.0, r=0.9, sigma=0.30, V0=0.6, kappa=20.0)

def limit_cycle(n=4, phi_b=1.0, rtol=1e-12, atol=1e-14, **kw):
    p = dict(BASE); p.update({k: v for k, v in kw.items() if k != 't_max'})
    m = Model(Pot(**p))
    try:
        s = m.run(m.bounce_state(phi_b), n, rtol=rtol, atol=atol, t_max=kw.get('t_max', 2e5))
    except ValueError as e:
        return {'error': str(e)}
    rows = cycle_table(m, s)
    if len(rows) < n:
        return {'error': 'only %d cycles, status %s' % (len(rows), s.message), 'n_phidot_zero': int(len(s.t_events[3]))}
    dN = [r['Delta_N'] for r in rows]; pb = [r['phi_b mod P'] for r in rows]
    return {'Delta_N_last': dN[-1], 'Delta_N_all': dN, 'phi_b_last': pb[-1], 'locked (|phi_b change| last two cycles)': abs(pb[-1]-pb[-2]),
            'Delta_phi/P last': rows[-1]['Delta_phi/P'], 'period_last': rows[-1]['period'], 'n_phidot_zero': int(len(s.t_events[3])),
            'max_abs_residual': float(np.max(np.abs(m.residual(s.y))))}

out = {'base': BASE}
t0 = time.time()
# 1. slope scan
sig = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85]
out['sigma_scan'] = {('%.2f' % sg): limit_cycle(sigma=sg) for sg in sig}
xs = np.array([sg for sg in sig if 'Delta_N_last' in out['sigma_scan']['%.2f' % sg]])
ys = np.array([out['sigma_scan']['%.2f' % sg]['Delta_N_last'] for sg in xs])
out['sigma_scan_fit'] = {'Delta_N * sigma': (xs*ys).tolist(), 'note': 'slow roll predicts Delta N ~ const/sigma'}
# 2. tuning of sigma to the quoted Delta N
target = 73.4161
f = lambda sg: limit_cycle(sigma=sg)['Delta_N_last'] - target
lo, hi = None, None
for a, b in zip(xs[:-1], xs[1:]):
    ya, yb = out['sigma_scan']['%.2f' % a]['Delta_N_last'] - target, out['sigma_scan']['%.2f' % b]['Delta_N_last'] - target
    if ya*yb < 0:
        lo, hi = a, b
if lo is not None:
    sg_star = brentq(f, lo, hi, xtol=1e-13, rtol=1e-14)
    h = 1e-5
    dNds = (limit_cycle(sigma=sg_star+h)['Delta_N_last'] - limit_cycle(sigma=sg_star-h)['Delta_N_last'])/(2*h)
    res = limit_cycle(sigma=sg_star, n=6, rtol=3e-14, atol=1e-16)
    out['tuned_to_73.4161'] = {'sigma_star': sg_star, 'bracket': [float(lo), float(hi)], 'dDeltaN/dsigma': dNds,
                               'sigma tolerance for Delta N within 0.00005 (6 digits)': abs(5e-5/dNds), 'relative': abs(5e-5/dNds)/sg_star,
                               'sigma tolerance for Delta N within 0.5': abs(0.5/dNds), 'relative_coarse': abs(0.5/dNds)/sg_star,
                               'check (tight tolerance, 6 cycles)': res,
                               'statement': 'Delta N = 73.4161 is obtained by setting one potential parameter; 6 digits of Delta N need 6 digits of sigma. No dynamics selects the value.'}
# 3. plateau width
out['P_scan_fixed_sigma_0.30'] = {('%.1f' % P): limit_cycle(P=P) for P in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0)}
out['P_scan_fixed_slope_sigma/P=0.025'] = {('%.1f' % P): limit_cycle(P=P, sigma=0.025*P) for P in (8.0, 10.0, 12.0, 14.0, 16.0)}
# 4. contrast rho_c/V_DE
out['contrast_scan'] = {('%g' % C): limit_cycle(V_DE=12.0/C) for C in (1e2, 1e3, 4e3, 1e4, 1e5, 1e6)}
# 5. well depth and steepness
out['V0_scan'] = {('%g' % v): limit_cycle(V0=v) for v in (0.06, 0.6, 6.0, 60.0)}
out['kappa_scan'] = {('%g' % k): limit_cycle(kappa=k) for k in (5.0, 10.0, 20.0, 50.0, 150.0, 500.0)}
out['wall_s'] = time.time()-t0
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
def show(d):
    return {k: (round(v['Delta_N_last'], 6), '%.1e' % v['locked (|phi_b change| last two cycles)'], round(v['Delta_phi/P last'], 6), v['n_phidot_zero']) if 'Delta_N_last' in v else v for k, v in d.items()}
for key in ('sigma_scan', 'P_scan_fixed_sigma_0.30', 'P_scan_fixed_slope_sigma/P=0.025', 'contrast_scan', 'V0_scan', 'kappa_scan'):
    print(key, json.dumps(show(out[key]), indent=0))
print(json.dumps(out.get('tuned_to_73.4161'), indent=1)); print(out['sigma_scan_fit'], out['wall_s'])
