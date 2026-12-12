#!/usr/bin/env python3
"""X2: return map of the bounce section iterated 1..4 times from 120 starts on the full circle (tuned model, attempt 2)."""
import json
import numpy as np
from glib import Pot, Model, cycle_table
SIG_STAR = json.load(open('g2c_scans.json'))['tuned_to_73.4161']['sigma_star']
TUNED = dict(V_DE=0.003, P=12.0, r=0.9, sigma=SIG_STAR, V0=0.6, kappa=20.0)
m = Model(Pot(**TUNED))
ref = cycle_table(m, m.run(m.bounce_state(1.0), 6, rtol=1e-12, atol=1e-14))[-1]
grid = np.linspace(0, 12.0, 121)[:-1]
rows = []
for pb in grid:
    r = {'phi_b0': float(pb), 'V(phi_b0)': float(m.pot.V(pb))}
    try:
        s = m.run(m.bounce_state(pb), 4, rtol=1e-12, atol=1e-14, t_max=4e5)
        t = cycle_table(m, s)
        r.update({'cycles': len(t), 'phidot sign changes': int(len(s.t_events[3])), 'phi_b after k cycles': [x['phi_b mod P'] for x in t],
                  'Delta_N': [x['Delta_N'] for x in t], 'Delta_phi/P': [x['Delta_phi/P'] for x in t]})
    except ValueError as e:
        r['error'] = str(e)
    rows.append(r)
ok = [r for r in rows if r.get('cycles') == 4]
dev = np.array([[abs(x - ref['phi_b mod P']) for x in r['phi_b after k cycles']] for r in ok])
dN1 = np.array([r['Delta_N'][0] for r in ok])
out = {'tuned_model': TUNED, 'reference': ref, 'starts': len(grid), 'completed 4 cycles': len(ok),
       'not completed': [r for r in rows if r.get('cycles') != 4],
       'starts with phidot sign change': [r['phi_b0'] for r in ok if r['phidot sign changes']],
       'max |phi_b - phi_b*| after 1, 2, 3, 4 cycles': dev.max(axis=0).tolist(),
       'number of starts farther than 1e-6 from the fixed point after 1, 2, 3, 4 cycles': (dev > 1e-6).sum(axis=0).tolist(),
       'first-cycle Delta_N: min, median, max': [float(dN1.min()), float(np.median(dN1)), float(dN1.max())],
       'starts with first-cycle Delta_N < 1 (no plateau phase in the first cycle)': [r['phi_b0'] for r in ok if r['Delta_N'][0] < 1],
       'table': rows}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'table'}, indent=1))
