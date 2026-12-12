#!/usr/bin/env python3
"""P6 support: dark-energy equation of state on my hot cycle for several plateau slopes; is the quoted (w0, wa) pair specific
or the generic thawing relation? w0 = w at Omega_phi = 0.685; wa from a least-squares CPL fit w = w0 + wa (1 - a) over 0.4 <= a <= 1
(w0 fixed to the value today), and from the local derivative -dw/da at a = 1. No tuning: slopes on a fixed grid, then interpolation in w0."""
import json, math
import numpy as np
from hotlib import Pot, Hot
out = {'rows': []}
for lam in (0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.2, 1.4):
    pot = Pot(lam=lam)
    m = Hot(pot, c_r=1e-6, c_m=1e-30, rtol=1e-11)
    r = m.run(m.bounce_state(1.5), n_bounces=3); cy = r['cycles'][-1]
    m2 = Hot(pot, c_r=1e-6, c_m=1e-30, rtol=1e-11, max_step=0.01)
    r2 = m2.run(m2.bounce_state(cy['u_b_next'], cy['rho_r_b_next'], cy['rho_m_b_next']), n_bounces=1, traj=True)
    tr = r2['traj']; N = np.array([s[1] for s in tr]); K = np.array([s[6] for s in tr]); V = np.array([s[7] for s in tr]); ph = np.array([s[2][0] for s in tr])
    t0 = [e for e in r2['events'] if e[0] == 'today'][-1]
    N0 = t0[2]; a = np.exp(N - N0); it = int(np.argmax(N))
    sel = (np.arange(len(N)) <= it) & (a >= 0.4) & (a <= 1.0)
    w = (K - V)/(K + V)
    w0 = float(np.interp(1.0, a[sel], w[sel]))
    x = 1 - a[sel]; wa_fit = float(np.sum((w[sel] - w0)*x)/np.sum(x*x))
    j = np.where(sel)[0]; wa_loc = float(-(w[j[-1]] - w[j[-8]])/(a[j[-1]] - a[j[-8]]))
    u0 = float(t0[3][0] % pot.P); lam_eff = float(lam*pot.g(u0)[1])
    out['rows'].append({'lam': lam, 'effective slope -V\'/V today': lam_eff, 'w0': w0, 'wa (CPL fit, 0.4 <= a <= 1)': wa_fit, 'wa (local -dw/da)': wa_loc,
                        'wa_fit/(1+w0)': wa_fit/(1 + w0), '(1+w0)/lam_eff^2': (1 + w0)/lam_eff**2, 'min w over 0.4<=a<=1': float(w[sel].min()), 'phantom crossing': bool((w[sel] < -1).any()),
                        'N_DE': cy['N_DE'], 'Delta_N': cy['Delta_N']})
rows = out['rows']
w0s = np.array([r['w0'] for r in rows]); was = np.array([r['wa (CPL fit, 0.4 <= a <= 1)'] for r in rows]); les = np.array([r['effective slope -V\'/V today'] for r in rows])
cmp = {}
for w0q, waq, cde in ((-0.9904, -0.0127, 0.5), (-0.9330, -0.0930, 1.4)):
    cmp['quoted c_de=%g' % cde] = {'w0 quoted': w0q, 'wa quoted': waq, 'my wa at the same w0 (interpolated)': float(np.interp(w0q, w0s, was)),
                                   'my effective slope at the same w0': float(np.interp(w0q, w0s, les)), 'quoted wa/(1+w0)': waq/(1 + w0q)}
out['comparison with the quoted pairs'] = cmp
out['generic relation'] = 'thawing quintessence: 1 + w0 = 0.44 lam_eff^2/3 * (...) and wa about -1.3 to -1.6 times (1 + w0) (Scherrer-Sen, Linder; from memory). No phantom crossing for a canonical scalar: w >= -1 always.'
out['note'] = 'the quoted range w0 in [-0.990, -0.933] corresponds to effective slopes about 0.26 to 0.68; DESI-like values (w0 about -0.75, wa about -0.9; from memory) are outside what any such model gives'
json.dump(out, open('p6_thawing.json', 'w'), indent=1, default=float)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print(json.dumps(cmp, indent=1))
