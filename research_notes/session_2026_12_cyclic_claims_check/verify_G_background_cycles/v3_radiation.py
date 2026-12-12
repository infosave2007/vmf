#!/usr/bin/env python3
"""v3: what is in this universe. Passive radiation, then my own reheating term Gamma = Gamma0 (E/rho_c)^2 (different from the builder's power 4).
Backgrounds: potential A and potential B, both fitted to Delta N = 73.4161 in v2b."""
import json
import numpy as np
from vlib import PotA, PotB, Model, table
fit = json.load(open('v2b_scans.json'))['fit_to_73.4161']
out = {}
KW = dict(method='DOP853', rtol=1e-12, atol=np.array([1e-14, 1e-14, 1e-15, 1e-12, 1e-290]), t_max=3e5)  # relative control for rho_r

def pots():
    return (('A contrast 1e3', PotA(sigma=fit['A contrast 1e3']['sigma_star'])), ('B', PotB(sigma=fit['B']['sigma_star'])))

# 1. passive radiation
for name, pot in pots():
    m = Model(pot); y0 = m.bounce_state(2.5, rr=1e-3*12.0)
    cyc = m.run(y0, 3, **KW); rows = table(m, cyc, y0)
    rr = [1e-3*12.0] + [r['rho_r_b'] for r in rows]
    rec = []
    for i, r in enumerate(rows):
        with np.errstate(divide='ignore'):
            lg = float(np.log(rr[i+1]/rr[i])) if rr[i+1] > 0 and rr[i] > 0 else None
        rec.append({'cycle': i + 1, 'Delta_N': r['Delta_N'], 'ln(rho_r ratio between bounces)': lg, '-4 Delta_N': -4*r['Delta_N'],
                    'log10 rho_r/rho_c at bounce': float(np.log10(rr[i+1]/12.0)) if rr[i+1] > 0 else 'underflow',
                    'comoving energy a^4 rho_r ratio': float(np.exp(lg + 4*r['Delta_N'])) if lg is not None else None,
                    'max_abs_residual': r['max_abs_residual']})
    out['passive radiation, ' + name] = rec
    print(name, rec)

# 2. reheating
for name, pot in pots():
    res = {}
    for G0 in (0.0, 0.03, 0.3, 3.0, 30.0):
        m = Model(pot, Gamma0=G0, Gpow=2); y0 = m.bounce_state(2.5)
        cyc = m.run(y0, 8, method='DOP853', rtol=1e-12, atol=1e-15, t_max=3e5); rows = table(m, cyc, y0)   # rho_r is regenerated at each bounce: absolute floor 1e-15 is enough
        rec = {'Delta_N per cycle': [r.get('Delta_N') for r in rows], 'rho_r/rho_c at bounce': [r.get('rho_r_b', 0)/12.0 if 'rho_r_b' in r else None for r in rows],
               'n_phidot_zero': [r.get('n_phidot_zero') for r in rows], 'status': rows[-1].get('status', 'ok'),
               'max_abs_residual': max(r.get('max_abs_residual', 0) for r in rows)}
        # radiation fraction and e-folds of radiation domination in the last full cycle
        good = [c for c in cyc if c[1] is not None and c[1].status == 1]
        if not good:
            res['Gamma0=%g' % G0] = rec; continue
        s1, s2 = good[-1]
        Y = s1.y; E, EP = m.E_EP(Y)
        frac = np.where(E > 1e-4, Y[4]/np.maximum(E, 1e-300), 0.0)      # away from the turnaround, where E -> 0
        dom = frac > 0.5
        Ndom = float(np.sum(np.diff(Y[3])[dom[:-1]])) if dom.any() else 0.0
        rec['max radiation fraction in expansion (last cycle, E > 1e-4)'] = float(frac.max())
        rec['entropy per comoving volume produced per cycle'] = 'S ~ a^3 rho_r^(3/4): rho_r at the bounce is the same each cycle, the comoving volume grows by exp(3 Delta N); in a fixed physical volume S_n = exp(-3 Delta N) S_(n-1) + u with u > 0 only because Gamma > 0'
        rec['e-folds with radiation fraction > 1/2 (last cycle)'] = Ndom
        # entropy bookkeeping: S per comoving volume ~ a^3 rho_r^(3/4), read at the moment of maximal rho_r a^4 after each bounce
        res['Gamma0=%g' % G0] = rec
        print(name, G0, json.dumps(rec)[:700])
    out['reheating Gamma0 (E/rho_c)^2, ' + name] = res
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
