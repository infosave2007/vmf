#!/usr/bin/env python3
"""X2 first attempt with the declared baseline parameters (no tuning)."""
import json, time
import numpy as np
from glib import Pot, Model, cycle_table
out = {'parameters': dict(V_DE=0.003, P=12.0, r=0.9, sigma=0.30, V0=0.6, kappa=150.0, Hm=1.0, phi_b=1.0)}
pot = Pot(); m = Model(pot)
y0 = m.bounce_state(1.0)
t0 = time.time()
s = m.run(y0, 4)
out['status'] = s.message; out['t_end'] = float(s.t[-1]); out['nfev'] = int(s.nfev); out['wall_s'] = time.time()-t0
out['theta_end/2pi'] = float(s.y[2, -1]/(2*np.pi))
out['n_phidot_zero'] = int(len(s.t_events[3])); out['n_turnarounds'] = int(len(s.t_events[2]))
out['max_abs_residual'] = float(np.max(np.abs(m.residual(s.y))))
out['min_phidot'] = float(s.y[1].min())
out['cycles'] = cycle_table(m, s)
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
