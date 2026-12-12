#!/usr/bin/env python3
"""Attempt 1 (declared kappa = 150): trapping of phi in a parasitic local minimum for intermediate sigma."""
import json
import numpy as np
from glib import Pot, Model, cycle_table
out = {}
for sg in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    p = Pot(sigma=sg); m = Model(p)
    s = m.run(m.bounce_state(1.0), 3, rtol=1e-12, atol=1e-14, t_max=2e5)
    rows = cycle_table(m, s)
    ph = np.linspace(0.5, 12.0, 2000001); V = p.V(ph); dV = np.diff(V)
    i_min = np.where((dV[:-1] < 0) & (dV[1:] > 0))[0]; i_max = np.where((dV[:-1] > 0) & (dV[1:] < 0))[0]
    out['sigma=%.1f' % sg] = {'cycles_completed_by_t=2e5': len(rows), 'Delta_N': [r['Delta_N'] for r in rows], 'phidot sign changes': int(len(s.t_events[3])),
                              'final phi mod P': float(np.mod(s.y[0, -1], p.P)), 'final H': float(m.H(s.y[2, -1])), 'e-folds so far': float(s.y[3, -1]),
                              'local minima of V (phi, V)': [[float(ph[i+1]), float(V[i+1])] for i in i_min], 'local maxima (phi, V)': [[float(ph[i+1]), float(V[i+1])] for i in i_max]}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
