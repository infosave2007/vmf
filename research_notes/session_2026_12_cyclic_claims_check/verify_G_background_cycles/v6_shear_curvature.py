#!/usr/bin/env python3
"""v6: Bianchi I shear (rho_s = S0 e^{-6N}, enters E and E+P) and positive curvature in the isotropic closed limit of Bianchi IX
(E = rho_m - Kc e^{-2N}, E + P = rho_m + p_m - (2/3) Kc e^{-2N}) in the same cuscuton law 3H^2 = F(E).
The anisotropic Bianchi IX of the builder is NOT rechecked here."""
import json
import numpy as np
from vlib import PotA, PotB, Model, table
fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
out = {}
KW = dict(method='DOP853', rtol=1e-12, atol=1e-14, t_max=3e5)
bgs = (('A fit contrast 1e3', lambda: PotA(sigma=fit['A contrast 1e3']['sigma_star']), 1e3),
       ('A fit contrast 4000', lambda: PotA(sigma=fit['A contrast 4000']['sigma_star'], V_DE=0.003), 4e3),
       ('B fit', lambda: PotB(sigma=fit['B']['sigma_star']), 1e3),
       ('A P=7 (Delta N = 0.87)', lambda: PotA(P=7.0), 1e3))
# Bianchi I
sh = {}
for name, mk, C in bgs:
    for f in (1e-6, 1e-3, 0.3):
        m = Model(mk(), S0=f*12.0); y0 = m.bounce_state(2.5)
        cyc = m.run(y0, 4, **KW); rows = table(m, cyc, y0)
        Ncum = np.cumsum([r.get('Delta_N', np.nan) for r in rows])
        sh['%s, shear fraction at first bounce %g' % (name, f)] = {
            'Delta_N per cycle': [r.get('Delta_N') for r in rows], 'log10 shear fraction at bounces 1..4': [float(np.log10(f) - 6*n/np.log(10)) for n in Ncum],
            'shear growth factor in one contraction exp(-6 N_contraction)': float(np.exp(-6*rows[-1]['N_contraction'])) if 'N_contraction' in rows[-1] else None,
            'max_abs_residual': max(r.get('max_abs_residual', 0) for r in rows), 'status': rows[-1].get('status', 'ok')}
        print(name, f, json.dumps(sh['%s, shear fraction at first bounce %g' % (name, f)])[:400], flush=True)
out['Bianchi I'] = sh
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
# closed FRW
cv = {}
for name, mk, C in bgs:
    for f in (2e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5):
        m = Model(mk(), Kc=f*12.0); y0 = m.bounce_state(2.5)
        cyc = m.run(y0, 5, **KW); rows = table(m, cyc, y0)
        Ncum = np.cumsum([r.get('Delta_N', np.nan) for r in rows])
        cv['%s, curvature fraction at first bounce %g' % (name, f)] = {
            'Delta_N per cycle': [r.get('Delta_N') for r in rows], 'curvature fraction at bounces 1..5 (f e^{-2N})': [float(f*np.exp(-2*n)) for n in Ncum],
            'n_phidot_zero': [r.get('n_phidot_zero') for r in rows],
            'max_abs_residual': max(r.get('max_abs_residual', 0) for r in rows), 'status': rows[-1].get('status', 'ok')}
        print(name, f, json.dumps(cv['%s, curvature fraction at first bounce %g' % (name, f)])[:500], flush=True)
    cv[name + ': analytic estimate of the threshold'] = {'contrast': C, 'contrast^(-2/3)': C**(-2.0/3.0),
        'reason': 'after the bounce kinetic energy falls as a^-6, curvature as a^-2; recollapse before the plateau if curvature exceeds V_DE when kinetic energy has fallen to V_DE: f > C^(-2/3) up to a factor of order one'}
out['closed FRW (isotropic limit of Bianchi IX)'] = cv
out['extrapolation'] = {'NVG contrast 5.7e45': 5.7e45**(-2.0/3.0), 'contrast 1e108': 1e108**(-2.0/3.0)}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
